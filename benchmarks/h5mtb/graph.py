"""CSR payloads and disk queries for direct, indexed and high-degree rows."""

import os
from time import perf_counter

import numpy as np

from .run import evict, measure, open_file, read_bytes

IDS = "network/nodes/ids"
WEIGHTS = "network/nodes/weights"
OFFSETS = "network/edges/offsets"
TARGETS = "network/edges/targets"
COUNTS = "network/edges/weights"
INDEX = "network/indexes/"
LABELS = "network/nodes/labels"
PAGE_ROWS = 1024
HUB_DEGREE = 8192


def prepare(case, small):
    rng = np.random.default_rng(369)
    n = 16384 if small else (1_000_000 if case == "grid" else 250_000)
    degrees = np.tile([4, 6], n // 2)
    rng.shuffle(degrees)
    if case == "sparse":
        degrees[:4] = HUB_DEGREE
    offsets = np.empty(n + 1, np.uint64)
    offsets[0] = 0
    np.cumsum(degrees, out=offsets[1:])
    sources = np.repeat(np.arange(n, dtype=np.int32), degrees)
    columns = np.arange(len(sources), dtype=np.int32) - offsets[sources].astype(
        np.int32
    )
    jumps = np.array([0, 1, -1, 1000, -1000, 2], np.int32)
    targets = ((sources + jumps[columns % len(jumps)]) % n).astype(np.uint32)
    counts = rng.geometric(0.4, len(sources)).astype(np.uint64)
    counts[columns == 0] *= 15
    weights = np.add.reduceat(counts, offsets[:-1].astype(np.int64))
    arrays = {
        IDS: np.arange(n, dtype=np.int64),
        WEIGHTS: weights,
        OFFSETS: offsets,
        TARGETS: targets,
        COUNTS: counts,
    }
    if case == "sparse":
        for start in offsets[:4].tolist():
            targets[start : start + HUB_DEGREE] = rng.choice(
                n, HUB_DEGREE, replace=False
            )
        arrays[IDS] = rng.permutation(n) * 1_000_000_007 + 41
        arrays[LABELS] = np.array(
            [f"state-{x:07d}" for x in rng.permutation(n)], dtype="S13"
        )
        for kind, field in (("id", IDS), ("label", LABELS)):
            order = np.argsort(arrays[field]).astype(np.uint32)
            keys = arrays[field][order]
            arrays[INDEX + kind + "_keys"] = keys
            arrays[INDEX + kind + "_rows"] = order
            arrays[INDEX + kind + "_directory"] = keys[::PAGE_ROWS]
    return arrays, rng.integers(4, n, size=128).tolist()


def public_ids(ids, rows):
    # Scalar lookups for low degree. Coalesce a hub's translations by page.
    if isinstance(ids, np.ndarray):
        return ids[rows].tolist()
    if len(rows) < 32:
        return [int(ids[int(i)]) for i in rows]
    order = rows.argsort()
    ordered = rows[order]
    pages = ordered // PAGE_ROWS
    boundaries = np.flatnonzero(np.diff(pages)) + 1
    result = np.empty(len(rows), np.int64)
    for group in np.split(order, boundaries):
        start = int(rows[group[0]]) // PAGE_ROWS * PAGE_ROWS
        result[group] = ids[start : start + PAGE_ROWS][rows[group] - start]
    return result.tolist()


class View:
    """Benchmark only. The hot path uses open handles and a small key directory."""

    def __init__(self, file):
        self.datasets = {k: file[k] for k in (IDS, WEIGHTS, OFFSETS, TARGETS, COUNTS)}
        self.sparse = INDEX in file
        self.indexes = {}
        self.file = file

    def row(self, key):
        if not self.sparse:
            return key
        kind = "id" if isinstance(key, int) else "label"
        if kind not in self.indexes:
            prefix = INDEX + kind
            self.indexes[kind] = (
                self.file[prefix + "_directory"][:],
                self.file[prefix + "_keys"],
                self.file[prefix + "_rows"],
            )
        directory, keys, rows = self.indexes[kind]
        page = int(directory.searchsorted(key, side="right")) - 1
        start = page * PAGE_ROWS
        block = keys[start : start + PAGE_ROWS]
        pos = int(block.searchsorted(key))
        assert block[pos] == key
        return int(rows[start + pos])

    def weight(self, key):
        return int(self.datasets[WEIGHTS][self.row(key)])

    def outgoing(self, key):
        row = self.row(key)
        d = self.datasets
        a, b = d[OFFSETS][row : row + 2]
        targets = d[TARGETS][a:b]
        ids = public_ids(d[IDS], targets) if self.sparse else targets.tolist()
        return dict(zip(ids, d[COUNTS][a:b].tolist(), strict=True))


def query_results(arrays, rows, outgoing):
    def expected(row):
        a, b = arrays[OFFSETS][row : row + 2]
        targets = arrays[TARGETS][a:b]
        return dict(
            zip(
                arrays[IDS][targets].tolist(), arrays[COUNTS][a:b].tolist(), strict=True
            )
        )

    if outgoing:
        return [expected(i) for i in rows]
    return arrays[WEIGHTS][rows].tolist()


def probe(path, arrays, rows, kind, stats):
    """Time a first access after eviction and a second pass with open handles."""
    outgoing = kind in ("out", "hub")
    keys = arrays[LABELS if kind == "label" else IDS][rows].tolist()
    expected = query_results(arrays, rows, outgoing)
    method = View.outgoing if outgoing else View.weight
    cold_ms, sizes, opening = [], [], []
    for key, reference in zip(keys[:8], expected[:8], strict=True):
        evict(path)
        before = read_bytes()
        start = perf_counter()
        with open_file(path) as file:
            os.posix_fadvise(file.id.get_vfd_handle(), 0, 0, os.POSIX_FADV_RANDOM)
            view = View(file)
            t = perf_counter()
            result = method(view, key)
            cold_ms.append(1000 * (perf_counter() - t))
            opening.append(1000 * (t - start))
        sizes.append(read_bytes() - before)
        assert result == reference
    stats[kind + "_open_ms"] = float(np.median(opening))
    stats[kind + "_cold_ms"] = float(np.median(cold_ms))
    stats[kind + "_cold_bytes"] = float(np.median(sizes))
    with open_file(path) as file:
        view = View(file)
        assert [method(view, k) for k in keys] == expected
        start = perf_counter()
        results = [method(view, k) for k in keys]
        stats[kind + "_warm_us"] = (perf_counter() - start) * 1e6 / len(keys)
        assert results == expected
        if kind == "hub":
            view.datasets[IDS] = view.datasets[IDS][:]
            start = perf_counter()
            results = [method(view, k) for k in keys]
            stats["hub_cached_ids_us"] = (perf_counter() - start) * 1e6 / len(keys)
            assert results == expected


def sweep(path):
    """Read all rows in batches and accumulate exact directed totals."""
    with open_file(path) as file:
        offsets, targets, counts = (file[k] for k in (OFFSETS, TARGETS, COUNTS))
        n = len(offsets) - 1
        total = 0
        for i in range(0, n, 16384):
            bounds = offsets[i : i + 16385]
            a, b = bounds[0], bounds[-1]
            rows = targets[a:b]
            weights = counts[a:b]
            if len(rows):
                assert rows.max() < n
                starts = bounds[:-1][bounds[1:] > bounds[:-1]]
                total += int(
                    np.add.reduceat(weights, (starts - a).astype(np.int64)).sum()
                )
        return total


def benchmark(path, arrays, queries, stats):
    def load():
        with open_file(path) as file:
            return {k: file[k][:] for k in arrays if not k.startswith(INDEX)}

    stats["nodes"] = len(arrays[IDS])
    stats["edges"] = len(arrays[TARGETS])
    evict(path)
    result = measure(stats, "load", load)
    assert all(np.array_equal(v, arrays[k]) for k, v in result.items())
    del result
    evict(path)
    total = measure(stats, "sweep", lambda: sweep(path))
    assert total == int(arrays[COUNTS].sum())
    shift = 8 * (stats["run"] - 1) % len(queries)
    queries = queries[shift:] + queries[:shift]
    probe(path, arrays, queries, "weight", stats)
    probe(path, arrays, queries, "out", stats)
    if LABELS in arrays:
        probe(path, arrays, queries, "label", stats)
        probe(path, arrays, list(range(4)), "hub", stats)
