"""Read-only local queries over a CSR snapshot."""

from numbers import Integral

import numpy as np

from .._private.arguments import (
    boolean,
    digest_label,
    edge_pairs,
    node_ids,
    node_reference,
    project_input,
)
from .._private.queries import probabilities
from ._common import BLOCK, MAP, PAGE, backend, bounds, fail, ranges, read_time
from ._common import block_size as check_size
from ._rows import checked_rows, gather, pair_keys
from ._tables import Lookup, find_sorted, label_of
from ._validation import basic


def _find_rows(ds, keys):
    """Resolve many IDs in a sorted column, reading only overlapping ranges."""
    keys, inverse = np.unique(keys, return_inverse=True)
    rows = np.empty(len(keys), dtype=np.intp)

    def search(lo, hi, start, stop):
        if start == stop:
            return
        if hi - lo > (BLOCK if stop - start > 32 else PAGE):
            mid = (lo + hi) // 2
            pivot = int(keys.searchsorted(ds[mid]))
            if not start <= pivot <= stop:
                fail(ds, "Unsorted lookup column")
            search(lo, mid, start, pivot)
            search(mid, hi, pivot, stop)
            return
        page = ds[lo:hi]
        wanted = keys[start:stop]
        pos = page.searchsorted(wanted)
        if pos[-1] == len(page):
            raise KeyError(int(wanted[-1]))
        invalid = page[pos] != wanted
        if invalid.any():
            raise KeyError(int(wanted[invalid][0]))
        rows[start:stop] = lo + pos

    search(0, len(ds), 0, len(keys))
    return rows[inverse]


class TransitionNetworkView:
    """A read-only network backed by an open h5mtb file. Use as a context manager."""

    def __init__(self, path, *, cache_mib=1, cache_ids=False, network_class=None):
        if network_class is None:
            from ..network import TransitionNetwork

            network_class = TransitionNetwork
        if (
            isinstance(cache_mib, bool)
            or not isinstance(cache_mib, Integral)
            or cache_mib < 0
        ):
            raise ValueError("cache_mib must be a nonnegative integer")
        self._budget = int(cache_mib) * 1024**2
        self._class = network_class
        self._lookups = {}
        self._members = None
        self._file = backend().File(
            path, "r", rdcc_nbytes=self._budget, rdcc_nslots=1009
        )
        try:
            basic(self._file, "network")
            self._net = self._file["network"]
            self._dt = read_time(self._net)
            self._direct = self._net.attrs["id_lookup"] == "direct"
            self._ids = self._net["nodes/ids"]
            self._cached = self._ids[:] if boolean(cache_ids, "cache_ids") else None
            self._weights = self._net["nodes/weights"]
            self._offsets = self._net["edges/offsets"]
            self._targets = self._net["edges/targets"]
            self._counts = self._net["edges/weights"]
            self._mapping = self._file.get(MAP)
            self._reverse = self._net.get("indexes/incoming")
        except BaseException:
            self.close()
            raise

    @property
    def closed(self):
        return not self._file

    def _check(self):
        if self.closed:
            raise ValueError("The network view is closed")

    def close(self):
        self._file.close()
        self._lookups.clear()
        self._members = None
        self._cached = None

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *exc):
        self.close()

    def load(self, *, storage=None):
        """Materialize an independent network in its saved or requested storage."""
        from ._snapshot import load

        self._check()
        return load(self._file, self._class, storage)

    @property
    def n_nodes(self):
        self._check()
        return len(self._ids)

    @property
    def n_edges(self):
        self._check()
        return len(self._targets)

    @property
    def dt(self):
        self._check()
        return self._dt

    @property
    def storage(self):
        self._check()
        return self._net.attrs["storage"]

    def _counter(self, name):
        self._check()
        return int(self._net.attrs[name])

    n_trajectories = property(lambda self: self._counter("n_trajectories"))
    n_frames = property(lambda self: self._counter("n_frames"))
    n_visits = property(lambda self: self._counter("n_visits"))
    n_transitions = property(lambda self: self._counter("n_transitions"))

    @property
    def has_incoming_index(self):
        self._check()
        return self._reverse is not None

    @property
    def track_microstates(self):
        self._check()
        return self._mapping is not None

    def _lookup(self, parent, kind, key):
        index = (parent.name, kind)
        if index not in self._lookups:
            if "indexes/" + kind not in parent:
                raise KeyError(key)
            self._lookups[index] = Lookup(parent, kind, self._budget)
        return self._lookups[index].row(key)

    def _id(self, row):
        if row >= self.n_nodes or row < 0:
            fail(self._ids, "Invalid referenced row")
        key = int(self._cached[row] if self._cached is not None else self._ids[row])
        if key < 0 or (self._direct and key != row):
            fail(self._ids, f"Invalid ID at row {row}")
        return key

    def _row(self, node):
        self._check()
        node = node_reference(node, "node")
        if isinstance(node, str):
            row = self._lookup(self._net, "label", node)
            if label_of(self._net["nodes"], self._id(row)) != node:
                fail(self._net, "Label index mismatch")
            return row
        if self._direct:
            if node >= self.n_nodes:
                raise KeyError(node)
            row = node
        else:
            row = self._lookup(self._net, "id", node)
        if self._id(row) != node:
            fail(self._ids, "Incorrect public ID index")
        return row

    def get_id(self, label):
        return self._id(self._row(digest_label(label)))

    def get_label(self, node):
        self._check()
        return label_of(self._net["nodes"], self._id(self._row(node)))

    def node_weight(self, state):
        return int(self._weights[self._row(state)])

    def _rows(self, keys):
        if not isinstance(keys, np.ndarray):
            if any(isinstance(k, str) for k in keys):
                return [self._row(k) for k in keys]
            keys = np.asarray(keys, dtype=np.int64)
        if self._direct:
            if len(keys) and keys.max() >= self.n_nodes:
                raise KeyError(int(keys[keys >= self.n_nodes][0]))
            stored = (
                self._cached[keys]
                if self._cached is not None
                else gather(self._ids, keys)
            )
            if not np.array_equal(stored, keys):
                fail(self._ids, "Incorrect direct ID lookup")
            return keys
        if len(keys) < 4:
            return [self._row(k) for k in keys]
        index = self._net["indexes/id"]
        rows = gather(index["rows"], _find_rows(index["keys"], keys))
        if not np.array_equal(self._public(rows), keys):
            fail(index, "Incorrect public ID index")
        return rows

    def get_node_weights(self, nodes=None):
        """Read selected weights in input order, including repeated nodes."""
        self._check()
        if nodes is None:
            return self._weights[:]
        return gather(self._weights, self._rows(node_ids(nodes)))

    def _public(self, rows):
        if len(rows) and int(rows.max()) >= self.n_nodes:
            fail(self._net, "Invalid referenced target row")
        if self._direct:
            return rows
        ids = (
            self._cached[rows] if self._cached is not None else gather(self._ids, rows)
        )
        if np.any(ids < 0):
            fail(self._ids, "Invalid referenced public ID")
        return ids

    def _out(self, row):
        result = {}
        for _, targets, counts in checked_rows(self, np.array([row], np.intp)):
            ids = self._public(targets)
            before = len(result)
            result.update(zip(ids.tolist(), counts.tolist(), strict=True))
            if len(result) != before + len(targets):
                fail(self._ids, "Duplicate public ID in outgoing row")
        return result

    def out_edges(self, source):
        return self._out(self._row(source))

    def edge_weight(self, source, target):
        row, dst = self._row(source), self._row(target)
        value = 0
        for _, targets, counts in checked_rows(self, np.array([row], np.intp)):
            hits = np.flatnonzero(targets == dst)
            if len(hits):
                value = int(counts[hits[0]])
        return value

    def get_edge_weights(self, sources, targets):
        """Resolve aligned pairs, checking each distinct source only once."""
        return self._pair_values(sources, targets, False)

    def get_node_probabilities(self, nodes=None):
        """Selected visit fractions, or NaN for a graph without visits."""
        return probabilities(self.get_node_weights(nodes), self.n_visits)

    def get_transition_probabilities(self, sources, targets):
        """Return P(target | source) per pair, or NaN for zero outgoing strength."""
        return self._pair_values(sources, targets, True)

    def _pair_values(self, sources, targets, normalize):
        self._check()
        sources, targets = edge_pairs(sources, targets)
        src = np.asarray(self._rows(sources), dtype=np.intp)
        dst = np.asarray(self._rows(targets), dtype=np.intp)
        wanted, inverse = np.unique(
            pair_keys(src, dst, self.n_nodes), return_inverse=True
        )
        result = np.zeros(len(wanted), dtype=np.uint64)
        rows = np.unique(src)
        if normalize:
            strengths = np.zeros(len(rows), dtype=np.uint64)
        for a, b in ranges(len(rows)):
            for left, right, counts in checked_rows(self, rows[a:b]):
                if normalize:
                    np.add.at(strengths, rows.searchsorted(left), counts)
                keys = pair_keys(left, right, self.n_nodes)
                pos = np.minimum(wanted.searchsorted(keys), len(wanted) - 1)
                match = wanted[pos] == keys
                result[pos[match]] = counts[match]
        if normalize:
            return probabilities(result[inverse], strengths[rows.searchsorted(src)])
        return result[inverse]

    def _neighbors(self, source, include_self):
        row = self._row(source)
        edges = self._out(row)
        if not boolean(include_self, "include_self"):
            edges.pop(self._id(row), None)
        return edges

    def heaviest_out_edge(self, source, *, include_self=True):
        row = self._row(source)
        include_self = boolean(include_self, "include_self")
        best = None
        for _, targets, counts in checked_rows(self, np.array([row], np.intp)):
            if not include_self:
                mask = targets != row
                targets, counts = targets[mask], counts[mask]
            if len(counts):
                weight = int(counts.max())
                if best is None or weight >= best[1]:
                    key = int(self._public(targets[counts == weight]).min())
                    if best is None or weight > best[1] or key < best[0]:
                        best = (key, weight)
        return best

    def out_neighbors_by_weight(self, source, *, include_self=True):
        edges = self._neighbors(source, include_self)
        return sorted(edges, key=lambda key: (-edges[key], key))

    def in_edges(self, target, *, allow_scan=False):
        """Use a reverse index or explicitly authorize a full edge scan."""
        allow_scan = boolean(allow_scan, "allow_scan")
        row = self._row(target)
        if not self.has_incoming_index:
            if not allow_scan:
                raise ValueError(
                    "No incoming index. Set allow_scan=True to scan all edges."
                )
            key = self._id(row)
            return {s: w for s, t, w in self.iter_edges() if t == key}
        rev = self._reverse
        a, b = bounds(rev["offsets"], row, row + 1, self.n_edges).tolist()
        result = {}
        for i, j in ranges(b - a):
            sources = rev["sources"][a + i : a + j]
            positions = rev["edge_positions"][a + i : a + j]
            if np.any(gather(self._targets, positions) != row):
                fail(rev, "Invalid incoming target")
            left = gather(self._offsets, sources)
            right = gather(self._offsets, sources.astype(np.uint64) + 1)
            if np.any((positions < left) | (positions >= right)):
                fail(rev, "Invalid incoming source")
            result.update(
                zip(
                    self._public(sources).tolist(),
                    gather(self._counts, positions).tolist(),
                    strict=True,
                )
            )
        if len(result) != b - a:
            fail(rev, "Repeated incoming edge")
        return result

    def iter_node_blocks(self, *, block_size=BLOCK):
        """Yield bounded ID and weight columns in snapshot order."""
        for i, j in ranges(self.n_nodes, check_size(block_size)):
            self._check()
            ids = self._ids[i:j]
            if np.any(ids < 0) or (
                self._direct and not np.array_equal(ids, np.arange(i, j))
            ):
                fail(self._ids, f"Invalid public IDs at row {i}")
            yield ids, self._weights[i:j]

    def iter_edge_blocks(self, *, block_size=BLOCK):
        """Yield public endpoint IDs and aligned counts in CSR order."""
        size = check_size(block_size)
        for i, j in ranges(self.n_nodes):
            self._check()
            for src, dst, counts in checked_rows(self, np.arange(i, j)):
                for a, b in ranges(len(src), size):
                    self._check()
                    yield (
                        self._public(src[a:b]).astype(np.int64, copy=False),
                        self._public(dst[a:b]).astype(np.int64, copy=False),
                        counts[a:b].astype(np.uint64, copy=False),
                    )

    def _records(self, blocks):
        for block in blocks:
            for record in zip(*(x.tolist() for x in block), strict=True):
                self._check()
                yield record

    def iter_nodes(self, *, block_size=BLOCK):
        yield from self._records(self.iter_node_blocks(block_size=block_size))

    def iter_edges(self, *, block_size=BLOCK):
        yield from self._records(self.iter_edge_blocks(block_size=block_size))

    @property
    def has_microstate_index(self):
        """Whether this view holds a reverse lookup in memory."""
        self._check()
        return self._members is not None

    def build_microstate_index(self):
        """Cache assignments by current ID for repeated reverse queries.

        Identity maps need no cache. A frozen map requires a pass over its
        two columns, independently of the graph edges and any trajectories.
        """
        if not self.track_microstates:
            raise ValueError("Microstate tracking is disabled")
        if self._members is not None or not self._mapping.attrs["frozen"]:
            return
        targets = self._mapping["node_ids"][:]
        states = self._mapping["state_ids"][:]
        if (
            np.any(targets < -1)
            or np.any(states < 0)
            or np.any(states[1:] <= states[:-1])
        ):
            fail(self._mapping, "Invalid microstate catalogue")
        order = targets.argsort(kind="stable")
        self._members = targets[order], states[order]

    def drop_microstate_index(self):
        self._check()
        self._members = None

    def microstates_of_node(self, node, *, allow_scan=False):
        """Return sorted source IDs. Opt in to a scan or build the view's index."""
        if not self.track_microstates:
            raise ValueError("Microstate tracking is disabled")
        allow_scan = boolean(allow_scan, "allow_scan")
        key = self._id(self._row(node))
        if not self._mapping.attrs["frozen"]:
            if self.node_for_microstate(key) != key:
                fail(self._mapping, "Invalid identity mapping")
            return np.array([key], dtype=np.int64)
        if self._members is not None:
            targets, states = self._members
            return states[
                targets.searchsorted(key) : targets.searchsorted(key, side="right")
            ].copy()
        if not allow_scan:
            raise ValueError(
                "Use build_microstate_index() or allow_scan=True for a frozen catalogue"
            )
        targets = self._mapping["node_ids"]
        states = self._mapping["state_ids"]
        parts = []
        for a, b in ranges(len(targets)):
            values = targets[a:b]
            if np.any(values < -1):
                fail(targets, f"Invalid assignment near row {a}")
            mask = values == key
            if mask.any():
                parts.append(states[a:b][mask])
        result = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
        if np.any(result < 0) or np.any(result[1:] <= result[:-1]):
            fail(states, "Invalid original IDs")
        return result

    def _source_row(self, state):
        if not self.track_microstates:
            raise ValueError("Microstate tracking is disabled")
        group = self._mapping
        key = node_reference(state, "state")
        if isinstance(key, str):
            row = self._lookup(group, "label", key)
            if (
                row >= len(group["state_ids"])
                or label_of(group, int(group["state_ids"][row])) != key
            ):
                fail(group, "Incorrect source label index")
        else:
            row = find_sorted(group["state_ids"], key)
        return row

    def source_id(self, state):
        row = self._source_row(state)
        return int(self._mapping["state_ids"][row])

    def node_for_microstate(self, state):
        row = self._source_row(state)
        group = self._mapping
        result = int(group["node_ids"][row])
        if result < -1 or (
            not group.attrs["frozen"] and result != int(group["state_ids"][row])
        ):
            fail(group, f"Invalid assignment at row {row}")
        if result != -1:
            try:
                self._row(result)
            except KeyError:
                fail(group, f"Unknown projected node {result}")
        return result

    def project_states(self, block):
        if not self.track_microstates:
            raise ValueError("Microstate tracking is disabled")
        codes, labels = project_input(block)
        if labels:
            codes = codes.copy()
            lookup = np.asarray([self.source_id(s) for s in labels], dtype=np.int64)
            encoded = codes < -1
            codes[encoded] = lookup[-2 - codes[encoded]]
        result = np.full(len(codes), -1, dtype=np.int64)
        valid = codes >= 0
        keys, inverse = np.unique(codes[valid], return_inverse=True)
        rows = _find_rows(self._mapping["state_ids"], keys)
        targets = gather(self._mapping["node_ids"], rows)
        if np.any(targets < -1) or (
            not self._mapping.attrs["frozen"] and not np.array_equal(keys, targets)
        ):
            fail(self._mapping, "Invalid projected node")
        try:
            self._rows(targets[targets >= 0])
        except KeyError as exc:
            fail(self._mapping, f"Unknown projected node {exc}")
        result[valid] = targets[inverse]
        return result
