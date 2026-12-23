"""Paged lookup and lossless UTF-8 byte columns for h5mtb."""

from itertools import islice

import numpy as np

from ._common import BLOCK, PAGE, bounds, column, fail, offsets, ranges, subgroup

# SQLite emits tuples with Python objects. Use smaller page-aligned batches
# for the index writer than for the native numeric transfer buffers.
INDEX_BATCH = 8 * PAGE


def batches(rows, size=BLOCK):
    rows = iter(rows)
    while part := list(islice(rows, size)):
        yield part


def init_labels(db):
    db.execute(
        "CREATE TABLE names(id INTEGER, name BLOB, position INTEGER, generated INTEGER)"
    )


def add_labels(db, pairs):
    db.executemany("INSERT INTO names VALUES(?,?,?,?)", pairs)


def write_strings(layout, group, count, nbytes, blocks):
    starts = layout.column(group, "offsets", count + 1, "<u8")
    data = layout.column(group, "bytes", nbytes, "u1")
    starts[0] = pos = 0
    i = 0
    for values in blocks:
        raw = b"".join(values)
        data[pos : pos + len(raw)] = np.frombuffer(raw, "u1")
        starts[i + 1 : i + len(values) + 1] = pos + np.cumsum(
            [len(x) for x in values], dtype=np.uint64
        )
        pos += len(raw)
        i += len(values)
    if i != count or pos != nbytes:
        raise ValueError("Mismatched UTF-8 column lengths")


def write_labels(layout, db, parent, row_type=None):
    """Sort sequential runs once per ordering, emitting aligned columns together."""
    count, nbytes = db.execute(
        "SELECT count(*),sum(length(name)) FROM names"
    ).fetchone()
    if count:
        group = parent.create_group("labels")
        ids = layout.column(group, "ids", count, "<i8")
        flags = (
            layout.column(group, "generated", count, "u1") if row_type is None else None
        )

        def owners():
            pos = 0
            for values in batches(
                db.execute("SELECT id,name,generated FROM names ORDER BY id"),
                INDEX_BATCH,
            ):
                end = pos + len(values)
                ids[pos:end] = [x[0] for x in values]
                if flags is not None:
                    flags[pos:end] = [x[2] for x in values]
                yield [x[1] for x in values]
                pos = end

        write_strings(layout, group, count, nbytes, owners())
        if row_type is not None:
            index = parent.parent if parent.name == "/network/nodes" else parent
            index = index.create_group("indexes/label")
            rows = layout.column(index, "rows", count, row_type)
            db.execute("CREATE TABLE directory(name BLOB)")

            def keys():
                pos = 0
                for values in batches(
                    db.execute("SELECT name,position FROM names ORDER BY name"),
                    INDEX_BATCH,
                ):
                    end = pos + len(values)
                    rows[pos:end] = [x[1] for x in values]
                    names = [x[0] for x in values]
                    db.executemany(
                        "INSERT INTO directory VALUES(?)",
                        ((name,) for name in names[::PAGE]),
                    )
                    yield names
                    pos = end

            write_strings(layout, index.create_group("keys"), count, nbytes, keys())
            size = db.execute("SELECT sum(length(name)) FROM directory").fetchone()[0]
            first = (
                x[0] for x in db.execute("SELECT name FROM directory ORDER BY rowid")
            )
            write_strings(
                layout,
                index.create_group("directory"),
                (count + PAGE - 1) // PAGE,
                size,
                batches(first),
            )
            db.execute("DROP TABLE directory")
    db.execute("DROP TABLE names")


def write_id_index(layout, db, net, n, row_type):
    index = net.create_group("indexes/id")
    keys = layout.column(index, "keys", n, "<i8")
    rows = layout.column(index, "rows", n, row_type)
    directory = layout.column(index, "directory", (n + PAGE - 1) // PAGE, "<i8")
    start = 0
    for values in batches(
        db.execute("SELECT id,position FROM ids ORDER BY id"), INDEX_BATCH
    ):
        end = start + len(values)
        ids = np.asarray([p[0] for p in values], dtype=np.int64)
        keys[start:end] = ids
        rows[start:end] = [p[1] for p in values]
        directory[start // PAGE : (end + PAGE - 1) // PAGE] = ids[::PAGE]
        start = end


def string_schema(group, count):
    data = column(group, "bytes", "u1")
    offsets(group, count, len(data))


def label_schema(parent, trajectory=False):
    if "labels" not in parent:
        return 0
    group = subgroup(parent, "labels")
    count = len(column(group, "ids", "<i8"))
    string_schema(group, count)
    if trajectory:
        column(group, "generated", "u1", count)
    return count


def index_schema(parent, kind, count, row_type):
    index = subgroup(parent, "indexes/" + kind)
    column(index, "rows", row_type, count)
    for key, size in [("keys", count), ("directory", (count + PAGE - 1) // PAGE)]:
        if kind == "id":
            column(index, key, "<i8", size)
        else:
            string_schema(subgroup(index, key), size)


def raw_strings(group, start, end):
    data = group["bytes"]
    limits = bounds(group["offsets"], start, end, len(data), True)
    pos = int(limits[0])
    raw = data[pos : int(limits[-1])].tobytes()
    limits = (limits - pos).tolist()
    return [raw[a:b] for a, b in zip(limits, limits[1:])]


def strings(group, start, end):
    try:
        result = [s.decode("utf-8") for s in raw_strings(group, start, end)]
    except UnicodeError:
        fail(group, f"Invalid UTF-8 at rows {start} to {end}")
    if any(not s.strip() for s in result):
        fail(group, f"Blank label at rows {start} to {end}")
    return result


def label_blocks(parent):
    if "labels" in parent:
        group = parent["labels"]
        ids = group["ids"]
        previous = -1
        for start, end in ranges(len(ids)):
            owners = ids[start:end]
            if owners[0] <= previous or np.any(owners[1:] <= owners[:-1]):
                fail(ids, f"Unsorted or duplicate owners at row {start}")
            previous = int(owners[-1])
            yield list(zip(owners.tolist(), strings(group, start, end), strict=True))


def find_sorted(ds, key):
    """Search a sorted ID column without transferring the full column."""
    lo, hi = 0, len(ds)
    while hi - lo > PAGE:
        mid = (hi + lo) // 2
        if int(ds[mid]) < key:
            lo = mid + 1
        else:
            hi = mid + 1
    page = ds[lo:hi]
    pos = int(page.searchsorted(key))
    if pos >= len(page) or int(page[pos]) != key:
        raise KeyError(key)
    return lo + pos


def label_of(parent, owner):
    if "labels" not in parent:
        return None
    group = parent["labels"]
    try:
        pos = find_sorted(group["ids"], owner)
    except KeyError:
        return None
    return strings(group, pos, pos + 1)[0]


class Lookup:
    """Keep only a small directory, or binary-search the page boundaries."""

    def __init__(self, parent, kind, budget):
        self.index = parent["indexes/" + kind]
        self.rows = self.index["rows"]
        self.text = kind == "label"
        self.keys = self.index["keys"]
        self.directory = self.index["directory"]
        self.pages = (len(self.rows) + PAGE - 1) // PAGE
        self.cached = None
        size = (
            len(self.directory["bytes"]) + self.pages * 48
            if self.text
            else self.pages * 8
        )
        if size <= budget:
            self.cached = self.read(self.directory, 0, self.pages)

    def read(self, ds, a, b):
        return raw_strings(ds, a, b) if self.text else ds[a:b]

    def row(self, key):
        from bisect import bisect_left, bisect_right

        value = key.encode("utf-8") if self.text else key
        if self.cached is not None:
            page = bisect_right(self.cached, value) - 1
        else:
            lo, hi = 0, self.pages
            while lo < hi:
                mid = (lo + hi) // 2
                if self.read(self.directory, mid, mid + 1)[0] <= value:
                    lo = mid + 1
                else:
                    hi = mid
            page = lo - 1
        if page < 0:
            raise KeyError(key)
        start = page * PAGE
        block = self.read(self.keys, start, min(start + PAGE, len(self.rows)))
        i = bisect_left(block, value)
        if i == len(block) or block[i] != value:
            raise KeyError(key)
        return int(self.rows[start + i])
