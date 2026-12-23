"""Trajectory archives and bounded ingestion of independent discrete runs."""

import csv
import os
from dataclasses import dataclass, field
from itertools import chain
from numbers import Integral
from pathlib import Path

import numpy as np

from .._private.arguments import (
    _sequence,
    boolean,
    digest_dt,
    digest_label,
    digest_storage,
    digest_trajectory,
    node_reference,
)
from .._rust import CountGraph
from ._common import (
    PAGE,
    Layout,
    backend,
    bounds,
    compatible,
    fail,
    publish,
    ranges,
    read_time,
    scratch,
    store_time,
)
from ._common import block_size as check_size
from ._tables import add_labels, batches, init_labels, label_blocks, write_labels
from ._validation import basic

DEFAULT_BLOCK = 262144
MAX_ID = 2**63 - 1


@dataclass(frozen=True)
class TrajectoryBlock:
    """One slice of a trajectory. The stream shares its state dictionary."""

    trajectory_index: int
    position: int
    states: np.ndarray
    end_of_trajectory: bool
    dt: object = None
    labels: dict = field(default_factory=dict, repr=False, compare=False)
    generated: set = field(default_factory=set, repr=False, compare=False)


def _rows(rows):
    if isinstance(rows, np.ndarray) and rows.ndim not in (1, 2):
        raise ValueError("Expected a vector or matrix of states")
    if isinstance(rows, (str, bytes)):
        raise ValueError("Expected trajectories or a block stream")
    iterator = iter(rows)
    try:
        first = next(iterator)
    except StopIteration:
        raise ValueError("Empty trajectory collection") from None
    if isinstance(first, TrajectoryBlock) or _sequence(first):
        yield from chain((first,), iterator)
    elif _sequence(rows):
        yield rows
    else:
        raise ValueError("Supply a sequence, an iterable of rows or trajectory blocks")


def _encode(part, local):
    values, names = digest_trajectory(part)
    data = np.asarray(values[0], dtype=np.int64)
    if names:
        codes = np.array(
            [local.setdefault(name, -2 - len(local)) for name in names], np.int64
        )
        mask = data < -1
        data[mask] = codes[-2 - data[mask]]
    return data


def _linked_id(net, relation, key):
    if relation == "mapped":
        return net._graph.source_id(key)
    if isinstance(key, str):
        return net.get_id(key)
    net.node_weight(key)
    return key


def _numeric_archive(group, layout, data, net, relation):
    """Fast path for a replayable integer matrix, without a staging file."""
    if np.ma.isMaskedArray(data) or data.ndim not in (1, 2) or not data.size:
        raise ValueError("Invalid trajectory matrix")
    low, high = int(data.min()), int(data.max())
    if low < -1 or high > MAX_ID:
        raise ValueError("Invalid state ID")
    width = data.shape[-1]
    n = data.size // width
    offsets = layout.column(group, "offsets", n + 1, "<u8")
    for i, j in ranges(n + 1):
        offsets[i:j] = np.arange(i, j, dtype=np.uint64) * width
    states = layout.column(group, "states", data.size, "<i4" if high < 2**31 else "<i8")
    for i, j in ranges(data.size, DEFAULT_BLOCK):
        chunk = data.flat[i:j]
        if relation != "independent":
            net._graph.check_states(
                np.asarray(chunk, dtype=np.int64), relation == "mapped"
            )
        states[i:j] = chunk


def _stage(rows, work, linked):
    """Spool one-shot input to disk to resolve late explicit IDs before encoding."""
    names = {}
    metadata = None
    run = pos = total = 0
    with (work / "codes").open("wb") as codes, (work / "ends").open("wb") as ends:
        ends.write((0).to_bytes(8, "little"))
        for item in _rows(rows):
            streamed = isinstance(item, TrajectoryBlock)
            if streamed:
                if metadata is None and run:
                    raise ValueError("Cannot mix rows and blocks")
                if (item.trajectory_index, item.position) != (run, pos):
                    raise ValueError("Invalid trajectory block boundary")
                boolean(item.end_of_trajectory, "end_of_trajectory")
                if metadata is None:
                    metadata = item
                elif (
                    item.labels is not metadata.labels
                    and item.labels != metadata.labels
                ) or (
                    item.generated is not metadata.generated
                    and item.generated != metadata.generated
                ):
                    raise ValueError("Inconsistent trajectory dictionaries")
                elif item.dt is not metadata.dt and (
                    item.dt is None
                    or metadata.dt is None
                    or not compatible(item.dt, metadata.dt)
                ):
                    raise ValueError("Incompatible sampling intervals")
                row = item.states
                if (
                    not isinstance(row, np.ndarray)
                    or row.ndim != 1
                    or row.dtype.kind not in "iu"
                ):
                    raise ValueError("Trajectory blocks require integer vectors")
            else:
                if metadata is not None:
                    raise ValueError("Cannot mix rows and blocks")
                row = item
            if not _sequence(row) or not len(row):
                raise ValueError("Trajectory rows must be nonempty sequences")
            for i, j in ranges(len(row), DEFAULT_BLOCK):
                data = _encode(row[i:j], names)
                if streamed and linked and item.generated:
                    # File-local codes must resolve by label in the linked catalogue.
                    keys, inverse = np.unique(data, return_inverse=True)
                    for k, state in enumerate(keys.tolist()):
                        if state in item.generated:
                            name = item.labels[state]
                            keys[k] = names.setdefault(name, -2 - len(names))
                    data = keys[inverse]
                codes.write(data.tobytes())
                total += len(data)
                pos += len(data)
            if not streamed or item.end_of_trajectory:
                run += 1
                pos = 0
                ends.write(total.to_bytes(8, "little"))
    if pos:
        raise ValueError("Incomplete last trajectory block")
    return total, run, names, metadata


def _read_parts(path, dtype):
    with path.open("rb") as data:
        while len(values := np.fromfile(data, dtype, count=DEFAULT_BLOCK)):
            yield values


def write_trajectories(
    file, db, work, layout, rows, dt, net=None, relation="independent"
):
    work = Path(work)
    group = file.create_group("trajectories")
    linked = relation != "independent"
    if isinstance(rows, np.ndarray) and rows.dtype.kind in "iu":
        store_time(group, 1 if dt is None else dt)
        _numeric_archive(group, layout, rows, net, relation)
        return
    total, runs, names, metadata = _stage(rows, work, linked)
    if metadata is not None and metadata.dt is not None:
        if (
            dt is not None
            and (linked or net is None)
            and not compatible(dt, metadata.dt)
        ):
            raise ValueError("Incompatible sampling intervals")
        dt = metadata.dt
    store_time(group, 1 if dt is None else dt)
    labels = {}
    generated = set()
    if metadata is not None:
        if not set(metadata.generated).issubset(metadata.labels):
            raise ValueError("Missing label for generated ID")
        for key, label in metadata.labels.items():
            if not isinstance(key, Integral):
                raise ValueError("Invalid dictionary ID")
            key = node_reference(key, "state")
            if linked and key in metadata.generated:
                continue
            labels[key] = digest_label(label)
        if len(set(labels.values())) != len(labels):
            raise ValueError("Duplicate trajectory labels")
        if not linked:
            generated.update(metadata.generated)
    unused = set(labels)
    reserved = set()
    high = -1
    for codes in _read_parts(work / "codes", np.int64):
        high = max(high, int(codes.max()))
        if linked:
            net._graph.check_states(
                codes[codes >= 0] if names else codes, relation == "mapped"
            )
        if names or unused:
            observed = np.unique(codes[codes >= 0]).tolist()
            unused.difference_update(observed)
            if names:
                reserved.update(observed)
    for key in unused:
        del labels[key]
        generated.discard(key)
    if linked:
        for key, label in labels.items():
            if _linked_id(net, relation, label) != key:
                raise ValueError(f"Conflicting binding for {label!r}")
    replacement = []
    candidate = 0
    for name in names:
        if linked:
            value = _linked_id(net, relation, name)
        else:
            while candidate in reserved or candidate in labels:
                candidate += 1
            value = candidate
            candidate += 1
        if value not in reserved:
            generated.add(value)
        labels[value] = name
        replacement.append(value)
        high = max(high, value)
    states = layout.column(group, "states", total, "<i4" if high < 2**31 else "<i8")
    replace = np.asarray(replacement, dtype=np.int64)
    pos = 0
    for codes in _read_parts(work / "codes", np.int64):
        if names:
            mask = codes < -1
            codes[mask] = replace[-2 - codes[mask]]
        states[pos : pos + len(codes)] = codes
        pos += len(codes)
    starts = layout.column(group, "offsets", runs + 1, "<u8")
    pos = 0
    for values in _read_parts(work / "ends", "<u8"):
        starts[pos : pos + len(values)] = values
        pos += len(values)
    init_labels(db)
    add_labels(
        db, ((s, name.encode(), 0, int(s in generated)) for s, name in labels.items())
    )
    write_labels(layout, db, group)


def save_trajectories(
    path, rows, *, dt=None, overwrite=False, compression="auto", checksum=False
):
    """Write a trajectory collection from sequences, arrays or trajectory blocks."""
    layout = Layout(compression, checksum)
    with publish(path, overwrite) as (file, work), scratch(work) as db:
        write_trajectories(file, db, work, layout, rows, dt)


def _stored_runs(path, size, *, batch=False):
    with backend().File(path, "r", rdcc_nbytes=1024**2) as file:
        basic(file, "trajectories")
        group = file["trajectories"]
        starts = group["offsets"]
        data = group["states"]
        # Read long slices even when there are many short independent runs.
        base = -1
        buffer = None
        for i, j in ranges(len(starts) - 1):
            limits = bounds(starts, i, j, len(data), True)
            width = int(limits[1] - limits[0])
            if batch and width <= size and np.all(np.diff(limits) == width):
                # Transfer whole runs in one call when their lengths agree.
                buffer = None
                for lo, hi in ranges(j - i, size // width):
                    a, b = int(limits[lo]), int(limits[hi])
                    values = data[a:b]
                    if np.any(values < -1):
                        fail(data, f"Invalid state near position {a}")
                    yield values.reshape(-1, width), True
                continue
            limits = limits.tolist()
            for a, b in zip(limits, limits[1:]):
                while a < b:
                    if buffer is None or a >= base + len(buffer):
                        base = a
                        buffer = data[base : base + size]
                        if np.any(buffer < -1):
                            fail(data, f"Invalid state near position {base}")
                    end = min(b, base + len(buffer))
                    yield buffer[a - base : end - base], end == b
                    a = end


def _text_runs(path, size, state_type, column, header, gap_token):
    delimiter = {".tsv": "\t", ".csv": ","}.get(path.suffix.lower())
    with path.open(encoding="utf-8", newline="") as handle:
        records = (
            csv.reader(handle, delimiter=delimiter, strict=True)
            if delimiter
            else ([s.rstrip("\r\n")] for s in handle)
        )
        if header:
            names = next(records, None)
            if names is None or len(set(names)) != len(names):
                raise ValueError(f"{path} has an invalid or ambiguous header")
            if isinstance(column, str):
                if column not in names:
                    raise ValueError(f"{path} has no column {column!r}")
                column = names.index(column)
        buf = []
        try:
            for num, record in enumerate(records, 1 + int(header)):
                if len(buf) == size:
                    yield buf, False
                    buf = []
                try:
                    value = record[column] if record or column else ""
                    if value == gap_token:
                        item = -1
                    elif state_type == "label":
                        if not value.strip():
                            raise ValueError("Blank label")
                        item = value
                    else:
                        item = int(value)
                        if not -1 <= item <= MAX_ID:
                            raise ValueError("ID out of range")
                except (IndexError, ValueError) as exc:
                    raise ValueError(f"{path}, record {num} — {exc}") from exc
                buf.append(item)
        except csv.Error as exc:
            raise ValueError(f"{path}, record {records.line_num} — {exc}") from exc
        if not buf:
            raise ValueError(f"Empty trajectory in {path}")
        yield buf, True


@dataclass
class Source:
    path: Path
    kind: str
    dt: object = None
    labels: dict = field(default_factory=dict)
    generated: set = field(default_factory=set)

    def runs(self, size, options):
        if self.kind == "h5":
            yield from _stored_runs(self.path, size)
        elif self.kind == "npy":
            arr = np.load(self.path, mmap_mode="r", allow_pickle=False)
            if arr.dtype.kind not in "iu" or arr.ndim not in (1, 2) or not arr.size:
                raise ValueError(
                    f"{self.path} requires a nonempty integer vector or matrix"
                )
            for row in arr[None, :] if arr.ndim == 1 else arr:
                for i, j in ranges(len(row), size):
                    values, _ = digest_trajectory(row[i:j])
                    yield values[0], j == len(row)
        else:
            yield from _text_runs(self.path, size, **options)


def _source(path):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return Source(path, "npy")
    if suffix in (".txt", ".tsv", ".csv"):
        return Source(path, "text")
    with backend().File(path, "r") as file:
        basic(file, "trajectories")
        group = file["trajectories"]
        source = Source(path, "h5", dt=read_time(group))
        pos = 0
        unique = set()
        for pairs in label_blocks(group):
            flags = group["labels/generated"][pos : pos + len(pairs)]
            pos += len(pairs)
            for (key, name), flag in zip(pairs, flags, strict=True):
                if name in unique or flag > 1:
                    fail(group, "Duplicate label or invalid generated flag")
                unique.add(name)
                source.labels[key] = name
                if flag:
                    source.generated.add(key)
        return source


class Collection:
    """Reconcile immutable numeric bindings before allocating file-local labels."""

    def __init__(self, path, dt, size, state_type, column, header, gap_token):
        self.size = check_size(size)
        header = boolean(header, "header")
        if state_type not in ("id", "label"):
            raise ValueError("state_type must be 'id' or 'label'")
        if isinstance(column, str):
            if not header:
                raise ValueError("Named columns require header=True")
        elif not isinstance(column, Integral) or isinstance(column, bool) or column < 0:
            raise ValueError("Invalid column")
        if gap_token is not None and not isinstance(gap_token, str):
            raise ValueError("gap_token must be a string")
        if state_type == "id" and gap_token is not None:
            try:
                token = int(gap_token)
            except ValueError:
                pass
            else:
                if token != -1:
                    raise ValueError("gap_token conflicts with numeric states")
        self.options = dict(
            state_type=state_type, column=column, header=header, gap_token=gap_token
        )
        paths = [path] if isinstance(path, (str, os.PathLike)) else path
        self.sources = [_source(p) for p in paths]
        if not self.sources:
            raise ValueError("Expected at least one trajectory file")
        self.dt = digest_dt(dt) if dt is not None else None
        self.labels = {}
        self.by_name = {}
        self.generated = set()
        self.reserved = set()
        self.next_id = 0
        for index, source in enumerate(self.sources):
            if source.dt is not None:
                if self.dt is not None and not compatible(self.dt, source.dt):
                    raise ValueError(f"Incompatible sampling interval in {source.path}")
                if self.dt is None:
                    self.dt = source.dt
            for key, name in source.labels.items():
                if key not in source.generated or len(self.sources) == 1:
                    if (
                        self.labels.get(key, name) != name
                        or self.by_name.get(name, key) != key
                    ):
                        prior = next(
                            s.path
                            for s in self.sources[:index]
                            if any(
                                (k == key or v == name) and k not in s.generated
                                for k, v in s.labels.items()
                            )
                        )
                        raise ValueError(
                            f"Conflicting state binding in {prior} and {source.path} for {key} and {name!r}"
                        )
                    self.labels[key] = name
                    self.by_name[name] = key
        if self.dt is None:
            self.dt = 1
        if len(self.sources) == 1:
            self.generated.update(self.sources[0].generated)
        elif any(
            s.generated or (s.kind == "text" and state_type == "label")
            for s in self.sources
        ):
            for s in self.sources:
                if s.kind == "text" and state_type == "label":
                    continue
                for block, _ in s.runs(self.size, self.options):
                    self.reserved.update(
                        k
                        for k in np.unique(block).tolist()
                        if k >= 0 and k not in s.generated
                    )

    def resolve(self, label):
        if label not in self.by_name:
            while self.next_id in self.reserved or self.next_id in self.labels:
                self.next_id += 1
            self.labels[self.next_id] = label
            self.by_name[label] = self.next_id
            self.generated.add(self.next_id)
            self.next_id += 1
        return self.by_name[label]

    def blocks(self):
        run = pos = 0
        for source in self.sources:
            for values, last in source.runs(self.size, self.options):
                if source.kind == "text":
                    values = np.fromiter(
                        (self.resolve(v) if isinstance(v, str) else v for v in values),
                        dtype=np.int64,
                        count=len(values),
                    )
                elif len(self.sources) > 1 and source.generated:
                    keys, first, inv = np.unique(
                        values, return_index=True, return_inverse=True
                    )
                    remap = keys.astype(np.int64)
                    for i in first.argsort():
                        k = int(keys[i])
                        if k in source.generated:
                            remap[i] = self.resolve(source.labels[k])
                    values = remap[inv]
                yield TrajectoryBlock(
                    run, pos, values, last, self.dt, self.labels, self.generated
                )
                pos += len(values)
                if last:
                    pos = 0
                    run += 1


def iter_trajectory_blocks(
    path,
    *,
    space="microstate",
    block_size=DEFAULT_BLOCK,
    dt=None,
    state_type="id",
    column=0,
    header=False,
    gap_token=None,
):
    """Yield original or projected integer observations without crossing runs."""
    inputs = Collection(path, dt, block_size, state_type, column, header, gap_token)
    if space == "microstate":
        yield from inputs.blocks()
        return
    if space != "network" or len(inputs.sources) != 1 or inputs.sources[0].kind != "h5":
        raise ValueError("Network projection requires one linked h5mtb file")
    from .view import TransitionNetworkView

    with TransitionNetworkView(inputs.sources[0].path) as view:
        relation = view._file.attrs.get("relation", "independent")
        if relation == "independent":
            raise ValueError("No declared relationship between graph and trajectories")
        if not compatible(inputs.dt, view.dt):
            raise ValueError("Conflicting linked sampling intervals")
        if len(inputs.labels) >= PAGE:
            # Sequentially verify a large linked dictionary instead of doing
            # a separate on-disk label lookup for every source state.
            parent = view._net["nodes"] if relation == "identity" else view._mapping
            found = 0
            for block in label_blocks(parent):
                found += sum(
                    inputs.labels.get(state) == label for state, label in block
                )
            if found != len(inputs.labels):
                fail(parent, "Conflicting linked labels")
        else:
            for state, label in inputs.labels.items():
                actual = (
                    view.get_id(label)
                    if relation == "identity"
                    else view.source_id(label)
                )
                if state != actual:
                    raise ValueError(f"Conflicting linked state {state}")
        for block in inputs.blocks():
            values = block.states
            if relation == "mapped":
                values = view.project_states(values)
            else:
                view._rows(np.unique(values[values >= 0]))
            yield TrajectoryBlock(
                block.trajectory_index,
                block.position,
                values,
                block.end_of_trajectory,
                inputs.dt,
            )


def from_file(
    cls,
    path,
    *,
    dt,
    storage,
    track_microstates,
    state_type,
    column,
    header,
    gap_token,
    block_size,
):
    inputs = Collection(path, dt, block_size, state_type, column, header, gap_token)
    graph = CountGraph(
        [], [], digest_storage(storage), boolean(track_microstates, "track_microstates")
    )
    batch = []
    size = 0

    def flush():
        nonlocal size
        if batch:
            graph.add_trajectories(batch)
            batch.clear()
            size = 0

    def pieces():
        if len(inputs.sources) == 1 and inputs.sources[0].kind == "h5":
            first = True
            for values, last in _stored_runs(
                inputs.sources[0].path, inputs.size, batch=True
            ):
                yield values, first
                first = last
        else:
            for block in inputs.blocks():
                yield block.states, block.position == 0

    for values, first in pieces():
        if not first:
            flush()
            graph.extend_trajectory(values[None, :])
        else:
            # Count a batch of rows at once, also for very short trajectories.
            batch.append(values[None, :] if values.ndim == 1 else values)
            size += values.size
            if size >= inputs.size or len(batch) >= 4096:
                flush()
    flush()
    if not graph.n_frames:
        raise ValueError("At least one valid state is required")
    for pairs in batches(inputs.labels.items()):
        graph.import_labels(pairs, False)
    return cls._from_graph(graph, inputs.dt)
