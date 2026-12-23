"""Structural checks and explicit full scans for h5mtb archives."""

import sqlite3

import numpy as np

from ._common import (
    BLOCK,
    MAP,
    PAGE,
    WIDTHS,
    attr,
    backend,
    bounds,
    child,
    column,
    compatible,
    fail,
    header,
    integer_attr,
    offsets,
    ranges,
    read_time,
    scratch,
    subgroup,
)
from ._tables import batches, index_schema, label_blocks, label_schema, raw_strings


def graph_schema(file):
    net = subgroup(file, "network")
    read_time(net)
    storage = attr(net, "storage")
    if storage not in WIDTHS:
        fail(net, "Unknown storage mode")
    row_type, count_type = WIDTHS[storage]
    for key in ("n_visits", "n_transitions", "n_frames", "n_trajectories"):
        integer_attr(net, key, "u8")
    last = integer_attr(net, "last_id", "i8")
    if last < -1 or (
        last >= 0 and not (net.attrs["n_frames"] and net.attrs["n_trajectories"])
    ):
        fail(net, "Invalid last_id")
    if net.attrs["n_visits"] < net.attrs["n_transitions"] or (
        net.attrs["n_frames"] and not net.attrs["n_trajectories"]
    ):
        fail(net, "Invalid counters")
    nodes = subgroup(net, "nodes")
    edges = subgroup(net, "edges")
    n = len(column(nodes, "ids", "<i8"))
    column(nodes, "weights", "<u8", n)
    e = len(column(edges, "targets", row_type))
    column(edges, "weights", count_type, e)
    offsets(edges, n, e)
    if storage != "large" and max(n, e) > 2**32:
        fail(net, "Declared storage is too narrow")
    if "indexes" in net:
        subgroup(net, "indexes")
    lookup = attr(net, "id_lookup")
    if lookup == "sorted":
        index_schema(net, "id", n, row_type)
    elif lookup != "direct":
        fail(net, "Invalid ID lookup")
    names = label_schema(nodes)
    if names:
        index_schema(net, "label", names, row_type)
    if "indexes/incoming" in net:
        rev = subgroup(net, "indexes/incoming")
        offsets(rev, n, e)
        for key in ("sources", "edge_positions"):
            column(rev, key, row_type, e)
    if "mappings" in file:
        mapping = subgroup(file, MAP)
        if integer_attr(mapping, "frozen", "u1") > 1:
            fail(mapping, "Invalid frozen flag")
        m = len(column(mapping, "state_ids", "<i8"))
        column(mapping, "node_ids", "<i8", m)
        names = label_schema(mapping)
        if names:
            index_schema(mapping, "label", names, "<u8")


def trajectory_schema(file):
    group = subgroup(file, "trajectories")
    read_time(group)
    data = child(group, "states", backend().Dataset)
    if data.dtype not in (np.dtype("<i4"), np.dtype("<i8")):
        fail(group, "Expected signed 32-bit or 64-bit states")
    column(group, "states", data.dtype)
    n = len(column(group, "offsets", "<u8")) - 1
    if n < 1 or not len(data):
        fail(group, "Empty trajectory collection")
    offsets(group, n, len(data))
    label_schema(group, trajectory=True)


def basic(file, scope):
    header(file)
    if scope not in ("all", "network", "trajectories"):
        raise ValueError("Expected scope='all', 'network' or 'trajectories'")
    for name, check in (("network", graph_schema), ("trajectories", trajectory_schema)):
        if name == scope or (scope == "all" and name in file):
            check(file)
    if scope == "all" and file.attrs.get("relation") in ("identity", "mapped"):
        if not compatible(read_time(file["network"]), read_time(file["trajectories"])):
            fail(file, "Incompatible linked sampling intervals")


def check_index(parent, kind, expected):
    index = parent["indexes/" + kind]
    keys = index["keys"]
    directory = index["directory"]
    pos = 0
    for block in batches(expected):
        end = pos + len(block)
        lo, hi = pos // PAGE, (end + PAGE - 1) // PAGE
        if kind == "label":
            values = raw_strings(keys, pos, end)
            first = raw_strings(directory, lo, hi)
        else:
            values = keys[pos:end].tolist()
            first = directory[lo:hi].tolist()
        if (
            first != values[::PAGE]
            or list(zip(values, index["rows"][pos:end].tolist(), strict=True)) != block
        ):
            fail(index, f"Incorrect lookup entries at {pos}")
        pos = end
    if pos != len(index["rows"]):
        fail(index, "Incorrect index length")


def check_catalogue(db, parent, table, ids):
    """Sort in temporary disk space. Validation never materializes a Rust graph."""
    db.execute(
        f"CREATE TABLE {table}(id INTEGER PRIMARY KEY, pos INTEGER, name BLOB UNIQUE)"
    )
    for i, j in ranges(len(ids)):
        values = ids[i:j]
        if np.any(values < 0):
            fail(ids, f"Negative ID at block {i}")
        db.executemany(
            f"INSERT INTO {table}(id,pos) VALUES(?,?)",
            zip(values.tolist(), range(i, j), strict=True),
        )
    for block in label_blocks(parent):
        cursor = db.executemany(
            f"UPDATE {table} SET name=? WHERE id=?",
            ((name.encode(), s) for s, name in block),
        )
        if cursor.rowcount != len(block):
            fail(parent, "Unknown label owner")
    if "labels" in parent and len(parent["labels/ids"]):
        index_parent = parent.parent if table == "nodes" else parent
        check_index(
            index_parent,
            "label",
            db.execute(
                f"SELECT name,pos FROM {table} WHERE name IS NOT NULL ORDER BY name"
            ),
        )


def check_graph(file, db, linked):
    from ._snapshot import edge_blocks

    net = file["network"]
    ids = net["nodes/ids"]
    weights = net["nodes/weights"]
    n = len(ids)
    last = int(net.attrs["last_id"])
    if (
        net.attrs["id_lookup"] == "direct"
        and "nodes/labels" not in net
        and MAP not in file
        and not linked
    ):
        for i, j in ranges(n):
            if not np.array_equal(ids[i:j], np.arange(i, j)):
                fail(ids, f"Incorrect direct ID lookup at {i}")
        if last >= n:
            fail(net, "Invalid continuation endpoint")
    else:
        check_catalogue(db, net["nodes"], "nodes", ids)
        if net.attrs["id_lookup"] == "sorted":
            check_index(net, "id", db.execute("SELECT id,pos FROM nodes ORDER BY id"))
        elif db.execute("SELECT 1 FROM nodes WHERE id!=pos LIMIT 1").fetchone():
            fail(ids, "Incorrect direct ID lookup")
        if (
            last != -1
            and not db.execute("SELECT 1 FROM nodes WHERE id=?", (last,)).fetchone()
        ):
            fail(net, "Invalid continuation endpoint")
    visits = sum(sum(weights[i:j].tolist()) for i, j in ranges(n))
    if visits != int(net.attrs["n_visits"]):
        fail(weights, "Invalid visit total")
    db.execute(
        "CREATE TABLE pairs(source INTEGER,target INTEGER,pos INTEGER,PRIMARY KEY(source,target)) WITHOUT ROWID"
    )
    total = 0
    previous = -1
    reverse = "indexes/incoming" in net
    for i, src, dst, counts in edge_blocks(net["edges"], n):
        if reverse:
            positions = range(len(src))
        else:
            # Only the two boundary rows can have duplicates in another block.
            # Keep those on disk, even for a row too large for a single buffer.
            order = np.lexsort((dst, src))
            a, b = order[:-1], order[1:]
            if np.any((src[a] == src[b]) & (dst[a] == dst[b])):
                fail(net["edges/targets"], f"Duplicate target near position {i}")
            positions = np.flatnonzero((src == src[0]) | (src == src[-1]))
        db.executemany(
            "INSERT INTO pairs VALUES(?,?,?)",
            zip(
                src[positions].tolist(),
                dst[positions].tolist(),
                (i + int(k) for k in positions),
                strict=True,
            ),
        )
        # Accumulate in Python integers even at the maximum unsigned count.
        source = src.tolist()
        first = source[0]
        w = weights[first : source[-1] + 1].tolist()
        for row, value in zip(source, counts.tolist(), strict=True):
            if row != previous:
                remaining = w[row - first]
                previous = row
            remaining -= value
            total += value
            if remaining < 0:
                fail(weights, f"Outgoing counts exceed visits at row {row}")
    if total != int(net.attrs["n_transitions"]):
        fail(net, "Invalid transition total")
    if reverse:
        rev = net["indexes/incoming"]
        off = rev["offsets"]
        e = len(rev["sources"])
        for i, j in ranges(n):
            limits = bounds(off, i, j, e)
            for a in range(int(limits[0]), int(limits[-1]), BLOCK):
                b = min(a + BLOCK, int(limits[-1]))
                targets = (
                    limits.searchsorted(np.arange(a, b, dtype=np.uint64), side="right")
                    - 1
                    + i
                )
                data = zip(
                    rev["sources"][a:b].tolist(),
                    targets.tolist(),
                    rev["edge_positions"][a:b].tolist(),
                    strict=True,
                )
                cursor = db.executemany(
                    "DELETE FROM pairs WHERE source=? AND target=? AND pos=?", data
                )
                if cursor.rowcount != b - a:
                    fail(rev, f"Inconsistent incoming index at block {a}")
    if MAP in file:
        group = file[MAP]
        ids = group["state_ids"]
        check_catalogue(db, group, "states", ids)
        frozen = group.attrs["frozen"]
        if (
            not frozen
            and db.execute(
                "SELECT 1 FROM nodes LEFT JOIN states USING(id) WHERE states.id IS NULL OR states.name IS NOT nodes.name LIMIT 1"
            ).fetchone()
        ):
            fail(group, "Incomplete identity catalogue")
        prev = -1
        for i, j in ranges(len(ids)):
            states = ids[i:j]
            targets = group["node_ids"][i:j]
            if states[0] <= prev or np.any(states[1:] <= states[:-1]):
                fail(ids, "Unsorted source IDs")
            prev = int(states[-1])
            if not frozen and not np.array_equal(states, targets):
                fail(group, "Invalid identity mapping")
            check_membership(db, group, "nodes", targets)


def check_membership(db, group, table, values):
    for key in np.unique(values).tolist():
        if (
            key != -1
            and not db.execute(f"SELECT 1 FROM {table} WHERE id=?", (key,)).fetchone()
        ):
            fail(group, f"Unknown linked ID {key}")


def check_trajectories(file, db, linked):
    group = file["trajectories"]
    data = group["states"]
    starts = group["offsets"]
    for i, j in ranges(len(starts) - 1):
        bounds(starts, i, j, len(data), True)
    table = "states" if file.attrs.get("relation") == "mapped" else "nodes"
    db.execute(
        "CREATE TABLE labels(id INTEGER PRIMARY KEY,name BLOB UNIQUE,used INTEGER DEFAULT 0)"
    )
    pos = 0
    for pairs in label_blocks(group):
        flags = group["labels/generated"][pos : pos + len(pairs)]
        if np.any(flags > 1):
            fail(group, "Invalid generated flag")
        pos += len(pairs)
        db.executemany(
            "INSERT INTO labels(id,name) VALUES(?,?)",
            ((i, key.encode()) for i, key in pairs),
        )
    if (
        linked
        and db.execute(
            f"SELECT 1 FROM labels LEFT JOIN {table} USING(id) WHERE labels.name IS NOT {table}.name LIMIT 1"
        ).fetchone()
    ):
        fail(group, "Conflicting linked labels")
    for i, j in ranges(len(data)):
        block = data[i:j]
        if np.any(block < -1):
            fail(data, f"Invalid state at block {i}")
        if linked:
            check_membership(db, group, table, block)
        if pos:
            db.executemany(
                "UPDATE labels SET used=1 WHERE id=?",
                ((key,) for key in np.unique(block).tolist()),
            )
    if db.execute("SELECT 1 FROM labels WHERE used=0 LIMIT 1").fetchone():
        fail(group, "Unused trajectory label")


def validate(path, level="basic", scope="all"):
    """Check the schema or scan counts, labels, mappings and indexes on disk."""
    if level not in ("basic", "full"):
        raise ValueError("Expected level='basic' or 'full'")
    with backend().File(path, "r", rdcc_nbytes=1024**2) as file:
        basic(file, scope)
        groups = [
            g for g in ("network", "trajectories") if g in file and scope in ("all", g)
        ]
        if level == "full":
            with scratch() as db:
                try:
                    linked = (
                        len(groups) == 2 and file.attrs["relation"] != "independent"
                    )
                    if "network" in groups:
                        check_graph(file, db, linked)
                    if "trajectories" in groups:
                        check_trajectories(file, db, linked)
                except (sqlite3.IntegrityError, OverflowError) as exc:
                    fail(file, f"Invalid or duplicate record ({exc})")
        return {
            "valid": True,
            "level": level,
            "groups": tuple(groups),
            "version": (1, int(file.attrs["version_minor"])),
        }
