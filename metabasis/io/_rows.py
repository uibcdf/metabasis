"""Checked CSR reads for local queries and sequential graph scans."""

import sqlite3
from contextlib import nullcontext

import numpy as np

from ._common import BLOCK, PAGE, bounds, fail, ranges, scratch


def gather(ds, positions):
    """Read each touched page once, preserving duplicates and caller order."""
    positions = np.asarray(positions, dtype=np.intp)
    if not len(positions):
        return np.empty(0, dtype=ds.dtype)
    if positions.min() < 0 or positions.max() >= len(ds):
        fail(ds, "Invalid row reference")
    if len(positions) == 1:
        return np.array([ds[int(positions[0])]], dtype=ds.dtype)
    if positions[-1] - positions[0] == len(positions) - 1 and np.all(
        np.diff(positions) == 1
    ):
        return ds[positions[0] : positions[-1] + 1]
    step = ds.chunks[0] if ds.chunks else PAGE
    order = positions.argsort()
    pages = positions[order] // step
    result = np.empty(len(order), dtype=ds.dtype)
    for group in np.split(order, np.flatnonzero(np.diff(pages)) + 1):
        start = int(positions[group[0]]) // step * step
        result[group] = ds[start : start + step][positions[group] - start]
    return result


def pair_keys(sources, targets, n):
    """Comparable ordered pairs, packed when both row numbers fit in 32 bits."""
    if n <= 2**32:
        return (np.asarray(sources, dtype=np.uint64) << 32) | np.asarray(
            targets, dtype=np.uint64
        )
    keys = np.empty(len(sources), dtype=[("s", np.uint64), ("t", np.uint64)])
    keys["s"] = sources
    keys["t"] = targets
    return keys


def _repeated(keys):
    """Detect duplicates without allocating a hash table for every batch."""
    if len(keys) < 2:
        return False
    if keys.dtype.fields is None and np.all(keys[:-1] < keys[1:]):
        return False
    ordered = np.sort(keys)
    return np.any(ordered[1:] == ordered[:-1])


def _long_row(view, row, start, stop, remaining):
    """Track targets across buffers with at most 1 MiB of flags, or spill to disk."""
    seen = np.zeros(view.n_nodes, dtype=bool) if view.n_nodes <= 1024**2 else None
    with scratch() if seen is None else nullcontext() as db:
        if db is not None:
            db.execute("CREATE TABLE seen(target INTEGER PRIMARY KEY)")
        for a, b in ranges(stop - start):
            view._check()
            targets = view._targets[start + a : start + b]
            counts = view._counts[start + a : start + b]
            if np.any(targets >= view.n_nodes):
                fail(view._targets, f"Invalid target in row {row}")
            if seen is not None:
                if seen[targets].any() or _repeated(targets):
                    fail(view._targets, f"Repeated target in row {row}")
                seen[targets] = True
            else:
                try:
                    db.executemany(
                        "INSERT INTO seen VALUES(?)", ((k,) for k in targets.tolist())
                    )
                except sqlite3.IntegrityError:
                    fail(view._targets, f"Repeated target in row {row}")
            remaining -= sum(counts.tolist())
            if remaining < 0:
                fail(view._weights, f"Outgoing counts exceed visits at row {row}")
            yield np.full(len(counts), row, dtype=np.intp), targets, counts


def checked_rows(view, rows):
    """Read sorted distinct source rows, checking counts before filtering."""
    if not len(rows):
        return
    if len(rows) == 1:
        # The common local query should use contiguous HDF5 reads.
        row = int(rows[0])
        a, b = bounds(view._offsets, row, row + 1, view.n_edges).tolist()
        if a == b:
            return
        visits = int(view._weights[row])
        if b - a > BLOCK:
            yield from _long_row(view, row, a, b, visits)
            return
        targets = view._targets[a:b]
        counts = view._counts[a:b]
        if int(targets.max()) >= view.n_nodes:
            fail(view._targets, f"Invalid target in row {row}")
        if _repeated(targets):
            fail(view._targets, f"Repeated target in row {row}")
        if sum(counts.tolist()) > visits:
            fail(view._weights, f"Outgoing counts exceed visits at row {row}")
        yield np.full(len(targets), row, dtype=np.intp), targets, counts
        return
    limits = gather(view._offsets, np.column_stack((rows, rows + 1)).ravel())
    if limits[-1] > view.n_edges or np.any(limits[1:] < limits[:-1]):
        fail(view._offsets, f"Invalid offsets near row {rows[0]}")
    visits = gather(view._weights, rows)
    starts = limits[::2].astype(np.intp)
    degrees = limits[1::2].astype(np.intp) - starts
    ends = np.cumsum(degrees)
    first = base = 0
    while first < len(rows):
        view._check()
        stop = int(ends.searchsorted(base + BLOCK, side="right"))
        if stop == first:
            start = int(starts[first])
            yield from _long_row(
                view,
                int(rows[first]),
                start,
                start + int(degrees[first]),
                int(visits[first]),
            )
            stop += 1
        elif ends[stop - 1] > base:
            lengths = degrees[first:stop]
            src = np.repeat(rows[first:stop], lengths)
            local = ends[first:stop] - base - lengths
            positions = np.arange(len(src)) + np.repeat(
                starts[first:stop] - local, lengths
            )
            targets = gather(view._targets, positions)
            counts = gather(view._counts, positions)
            if np.any(targets >= view.n_nodes):
                fail(view._targets, f"Invalid target near row {rows[first]}")
            if _repeated(pair_keys(src, targets, view.n_nodes)):
                fail(view._targets, f"Repeated target near row {rows[first]}")
            # A rare near-uint64 count needs Python's wider integer accumulator.
            if int(counts.max()) <= (2**64 - 1) // len(src):
                active = lengths > 0
                sums = np.add.reduceat(counts, local[active], dtype=np.uint64)
                excessive = np.any(sums > visits[first:stop][active])
            else:
                excessive = any(
                    sum(counts[a : a + length].tolist()) > int(v)
                    for a, length, v in zip(
                        local, lengths, visits[first:stop], strict=True
                    )
                )
            if excessive:
                fail(
                    view._weights,
                    f"Outgoing counts exceed visits near row {rows[first]}",
                )
            yield src, targets, counts
        first = stop
        base = int(ends[first - 1])
