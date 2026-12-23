"""Bulk CSR transfer between a mutable Rust count graph and h5mtb."""

import numpy as np

from .._private.arguments import RELATIONS, boolean, digest_storage
from .._rust import CountGraph
from ._common import (
    BLOCK,
    MAP,
    WIDTHS,
    FormatError,
    Layout,
    bounds,
    fail,
    publish,
    ranges,
    read_time,
    scratch,
    store_time,
)
from ._tables import (
    add_labels,
    batches,
    init_labels,
    label_blocks,
    write_id_index,
    write_labels,
)


def edge_blocks(edges, n):
    """Expand only one transfer buffer of sources, including split hub rows."""
    offsets = edges["offsets"]
    targets = edges["targets"]
    weights = edges["weights"]
    for i, j in ranges(n):
        limits = bounds(offsets, i, j, len(targets))
        for a, b in (
            (p, min(p + BLOCK, int(limits[-1])))
            for p in range(int(limits[0]), int(limits[-1]), BLOCK)
        ):
            sources = (
                limits.searchsorted(np.arange(a, b, dtype=np.uint64), side="right")
                - 1
                + i
            )
            dest = targets[a:b]
            if np.any(dest >= n):
                fail(targets, f"Target row out of range at positions {a} to {b}")
            yield a, sources.astype(np.uint64), dest, weights[a:b]


def write_reverse(layout, db, net, n, e, row_type):
    db.execute(
        "CREATE TABLE reverse(target INTEGER, source INTEGER, pos INTEGER, PRIMARY KEY(target,pos)) WITHOUT ROWID"
    )
    for start, s, t, _ in edge_blocks(net["edges"], n):
        db.executemany(
            "INSERT INTO reverse VALUES(?,?,?)",
            zip(t.tolist(), s.tolist(), range(start, start + len(t)), strict=True),
        )
    group = net.create_group("indexes/incoming")
    off = layout.column(group, "offsets", n + 1, "<u8")
    sources = layout.column(group, "sources", e, row_type)
    positions = layout.column(group, "edge_positions", e, row_type)
    off[0] = pos = 0
    for i, j in ranges(n):
        degree = np.zeros(j - i, dtype=np.uint64)
        for target, count in db.execute(
            "SELECT target,count(*) FROM reverse WHERE target>=? AND target<? GROUP BY target",
            (i, j),
        ):
            degree[target - i] = count
        values = pos + np.cumsum(degree)
        off[i + 1 : j + 1] = values
        pos = int(values[-1])
    pos = 0
    for rows in batches(
        db.execute("SELECT source,pos FROM reverse ORDER BY target,pos")
    ):
        sources[pos : pos + len(rows)] = [row[0] for row in rows]
        positions[pos : pos + len(rows)] = [row[1] for row in rows]
        pos += len(rows)
    db.execute("DROP TABLE reverse")


def write_mapping(file, db, graph, layout):
    group = file.create_group(MAP)
    frozen, n = graph.mapping_info
    group.attrs["frozen"] = np.uint8(frozen)
    keys = layout.column(group, "state_ids", n, "<i8")
    vals = layout.column(group, "node_ids", n, "<i8")
    if (
        not frozen
        and file["network"].attrs["id_lookup"] == "direct"
        and not graph.label_count
    ):
        for i, j in ranges(n):
            keys[i:j] = vals[i:j] = np.arange(i, j, dtype=np.int64)
        return
    db.execute("CREATE TABLE state(id INTEGER PRIMARY KEY,target INTEGER,label BLOB)")
    for i, j in ranges(n):
        ids, targets, names = graph.export_map(i, j)
        labels = {s: name.encode() for s, name in names}
        db.executemany(
            "INSERT INTO state VALUES(?,?,?)",
            (
                (s, t, labels.get(s))
                for s, t in zip(ids.tolist(), targets.tolist(), strict=True)
            ),
        )
    init_labels(db)
    start = 0
    for rows in batches(db.execute("SELECT id,target,label FROM state ORDER BY id")):
        end = start + len(rows)
        keys[start:end] = [r[0] for r in rows]
        vals[start:end] = [r[1] for r in rows]
        add_labels(
            db,
            (
                (r[0], r[2], start + i, 0)
                for i, r in enumerate(rows)
                if r[2] is not None
            ),
        )
        start = end
    write_labels(layout, db, group, "<u8")
    db.execute("DROP TABLE state")


def write_network(file, db, net, layout, incoming):
    graph = net._graph
    n, e = graph.n_nodes, graph.n_edges
    group = file.create_group("network")
    group.attrs.update(storage=graph.storage, last_id=np.int64(graph.last_id))
    for key in ("n_visits", "n_transitions", "n_frames", "n_trajectories"):
        group.attrs[key] = np.uint64(getattr(graph, key))
    store_time(group, net.dt)
    row_type, count_type = WIDTHS[graph.storage]
    nodes = group.create_group("nodes")
    edges = group.create_group("edges")
    ids = layout.column(nodes, "ids", n, "<i8")
    weights = layout.column(nodes, "weights", n, "<u8")
    offsets = layout.column(edges, "offsets", n + 1, "<u8")
    targets = layout.column(edges, "targets", e, row_type)
    counts = layout.column(edges, "weights", e, count_type)
    offsets[0] = cursor = 0
    direct = True
    init_labels(db)
    for i, j in ranges(n):
        keys, w, degree, labels = graph.export_nodes(i, j)
        ids[i:j] = keys
        weights[i:j] = w
        if direct and not np.array_equal(keys, np.arange(i, j)):
            direct = False
            db.execute("CREATE TABLE ids(id INTEGER, position INTEGER)")
            db.executemany("INSERT INTO ids VALUES(?,?)", ((p, p) for p in range(i)))
        if not direct:
            db.executemany(
                "INSERT INTO ids VALUES(?,?)",
                zip(keys.tolist(), range(i, j), strict=True),
            )
        if labels:
            add_labels(db, ((s, name.encode(), pos, 0) for s, name, pos in labels))
            del labels
        ends = np.cumsum(degree, dtype=np.uint64)
        offsets[i + 1 : j + 1] = cursor + ends
        for a, b in ranges(int(ends[-1])):
            row = int(ends.searchsorted(a, side="right"))
            skip = a - int(ends[row - 1]) if row else a
            t, c = graph.export_edges(i + row, skip, b - a)
            targets[cursor + a : cursor + b] = t
            counts[cursor + a : cursor + b] = c
        cursor += int(ends[-1])
    if cursor != e:
        fail(edges, "Edge count changed during export")
    group.attrs["id_lookup"] = "direct" if direct else "sorted"
    write_labels(layout, db, nodes, row_type)
    if not direct:
        write_id_index(layout, db, group, n, row_type)
        db.execute("DROP TABLE ids")
    if incoming:
        write_reverse(layout, db, group, n, e, row_type)
    if graph.track_microstates:
        write_mapping(file, db, graph, layout)


def save(
    net,
    path,
    *,
    trajectories,
    relation,
    overwrite,
    compression,
    checksum,
    include_incoming,
):
    incoming = boolean(include_incoming, "include_incoming")
    if relation not in RELATIONS or (
        trajectories is None and relation != "independent"
    ):
        raise ValueError("Invalid relation or missing trajectory collection")
    if relation == "mapped" and not net.track_microstates:
        raise ValueError("A mapped archive requires track_microstates=True")
    layout = Layout(compression, checksum)
    with publish(path, overwrite) as (file, work), scratch(work) as db:

        def transfer():
            write_network(file, db, net, layout, incoming)
            if trajectories is not None:
                from .trajectory import write_trajectories

                file.attrs["relation"] = relation
                write_trajectories(
                    file, db, work, layout, trajectories, net.dt, net, relation
                )

        net._graph.with_snapshot(transfer)


def restore_map(group, graph):
    frozen = bool(group.attrs["frozen"])
    if frozen:
        empty = np.empty(0, dtype=np.int64)
        graph.import_map(empty, empty)
    else:
        if len(group["state_ids"]) != graph.n_nodes:
            fail(group, "Incomplete identity map")
    previous = -1
    for i, j in ranges(len(group["state_ids"])):
        ids = group["state_ids"][i:j]
        targets = group["node_ids"][i:j]
        if ids[0] <= previous or np.any(ids[1:] <= ids[:-1]):
            fail(group, f"Unsorted source IDs at {i}")
        previous = int(ids[-1])
        if frozen:
            graph.import_map(ids, targets)
        elif not np.array_equal(ids, targets) or not np.array_equal(
            graph.project(ids, []), ids
        ):
            fail(group, "Invalid identity mapping")
    count = 0
    for pairs in label_blocks(group):
        if frozen:
            graph.import_labels(pairs, True)
        elif any(graph.get_label(s) != name for s, name in pairs):
            fail(group, "Inconsistent source labels")
        count += len(pairs)
    if not frozen and count != graph.label_count:
        fail(group, "Incomplete source labels")


def load_graph(file, storage):
    net = file["network"]
    source = net.attrs["storage"]
    storage = source if storage is None else digest_storage(storage)
    n, e = len(net["nodes/ids"]), len(net["edges/targets"])
    if storage != "large" and max(n, e) > 2**32:
        raise OverflowError("Node or edge count exceeds 32-bit capacity")
    graph = CountGraph([], [], storage, MAP in file)
    try:
        ids, weights = net["nodes/ids"], net["nodes/weights"]
        for i, j in ranges(n):
            keys = ids[i:j]
            if net.attrs["id_lookup"] == "direct" and not np.array_equal(
                keys, np.arange(i, j)
            ):
                fail(ids, f"Incorrect direct ID lookup at {i}")
            graph.import_nodes(keys, weights[i:j])
        for pairs in label_blocks(net["nodes"]):
            graph.import_labels(pairs, False)
        strength = 0
        for _, s, t, w in edge_blocks(net["edges"], n):
            strength = graph.import_edges(
                s,
                t.astype(np.uint64, copy=False),
                w.astype(np.uint64, copy=False),
                strength,
            )
        if graph.n_visits != int(net.attrs["n_visits"]) or graph.n_transitions != int(
            net.attrs["n_transitions"]
        ):
            fail(net, "Inconsistent node or edge totals")
        graph.restore_history(
            int(net.attrs["n_frames"]),
            int(net.attrs["n_trajectories"]),
            int(net.attrs["last_id"]),
        )
        if MAP in file:
            restore_map(file[MAP], graph)
    except FormatError:
        raise
    except (ValueError, KeyError) as exc:
        fail(net, str(exc))
    return graph


def load(file, cls, storage):
    return cls._from_graph(load_graph(file, storage), read_time(file["network"]))
