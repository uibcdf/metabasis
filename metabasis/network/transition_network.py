"""Discrete-time transition networks."""

from copy import deepcopy

from argdigest import arg_digest
from smonitor import signal

from .._ackredit import record_network
from .._private.arguments import (
    NO_TRAJECTORIES,
    ArgumentError,
    boolean,
    digest_label,
    edge_pairs,
    node_ids,
    node_reference,
    project_input,
)
from .._private.queries import BLOCK, probabilities, ranges
from .._private.queries import block_size as check_size
from .._rust import CountGraph


class TransitionNetwork:
    """Count source visits and directed transitions between microstates.

    Parameters
    ----------
    trajectories
        Omit to start empty. Accepts integer IDs and string labels in a single
        sequence, several trajectories of possibly different lengths, or a 1D
        or 2D NumPy array. Each row is an independent trajectory. The integer
        -1 breaks a segment. New labels receive free IDs in first-seen order
        after reserving the explicit IDs of the entire batch.
    dt
        Common interval between successive observations, as a positive number
        in reduced units (default 1) or a time quantity recognized by PyUnitWizard.
    storage
        "standard" (default) uses 32-bit references and 64-bit edge counts.
        "compact" uses 32 bits for both. "large" uses 64 bits for both.
        Node weights and totals always use unsigned 64-bit integers.
    track_microstates
        Preserve the original states and their assignments through edits.
        Off by default. Tracking does not retain frame sequences.

    Each adjacent pair in a continuous segment adds one visit to its source
    and one transition, including a self-loop when the ID repeats. A terminal
    frame has no successor and contributes no automatic visit.
    The graph retains counts, original IDs and the last state for continuation.
    It does not retain the full trajectories.
    Individual nodes can be referenced by integer ID or a unique string
    supplied in a trajectory or assigned with set_label. Returned IDs stay numeric.
    Public IDs range from 0 to 2**63 - 1. With 32-bit references the network
    supports up to 2**32 distinct nodes and 2**32 distinct directed edges.
    Each compact edge can hold up to 2**32 - 1 transitions.
    Updates that exceed these limits raise OverflowError before changing the graph.
    The returned weight and probability dictionaries are independent snapshots.
    """

    __slots__ = ("_graph", "_dt", "_revision")

    @signal(tags=["network"])
    @arg_digest()
    def __init__(
        self,
        trajectories=NO_TRAJECTORIES,
        *,
        dt=1.0,
        storage="standard",
        track_microstates=False,
    ):
        rows, labels = trajectories
        graph = CountGraph(rows, labels, storage, track_microstates)
        if rows and not graph.n_frames:
            raise ArgumentError(
                code="MTB-E001",
                extra={
                    "argument": "trajectories",
                    "requirement": "at least one observed state",
                },
            )
        self._graph = graph
        self._revision = 0
        self._dt = dt
        record_network()

    @property
    def track_microstates(self) -> bool:
        """Whether original microstate assignments survive edits."""
        return self._graph.track_microstates

    def source_id(self, state: int | str) -> int:
        """Resolve an original ID or label, even if its node was removed."""
        return self._graph.source_id(node_reference(state, "state"))

    def node_for_microstate(self, state: int | str) -> int:
        """Resolve an original ID or label. Removed states return -1."""
        return self._graph.node_for_microstate(node_reference(state, "state"))

    def microstates_of_node(self, node: int | str):
        """Sorted original IDs assigned to this node, as an independent int64 array.

        Tracking is required. After the first edit, build a reverse index on
        first use. Later additions with no source states return an empty array.
        """
        return self._graph.microstates_of_node(node_reference(node, "node"))

    @property
    def has_microstate_index(self) -> bool:
        """Whether a reverse lookup has been allocated for the frozen catalogue."""
        return self._graph.has_microstate_index

    def build_microstate_index(self) -> None:
        """Prepare reverse lookups. Identity mappings need no storage."""
        self._graph.build_microstate_index()

    def drop_microstate_index(self) -> None:
        """Release the derived reverse lookup without changing assignments."""
        self._graph.drop_microstate_index()

    def project_states(self, block):
        """Project original observations onto current IDs, keeping gaps in place."""
        return self._graph.project(*project_input(block))

    @signal(tags=["network"])
    @arg_digest(archive=True)
    def save(
        self,
        path,
        *,
        trajectories=None,
        relation="independent",
        overwrite=False,
        compression="auto",
        checksum=False,
        include_incoming=False,
    ):
        """Atomically write a graph snapshot and optional discrete trajectories.

        A mapped archive uses original microstates. Identity archives use current
        nodes. An overwrite replaces the entire destination, including archives.
        """
        from ..io._snapshot import save

        save(
            self,
            path,
            trajectories=trajectories,
            relation=relation,
            overwrite=overwrite,
            compression=compression,
            checksum=checksum,
            include_incoming=include_incoming,
        )

    @classmethod
    def load(cls, path, *, storage=None):
        """Restore a mutable graph from its saved counts and continuation state."""
        with cls.open(path) as view:
            return view.load(storage=storage)

    @classmethod
    def open(cls, path, *, cache_mib=1, cache_ids=False):
        """Open a context-managed read-only h5mtb snapshot."""
        from ..io import TransitionNetworkView

        return TransitionNetworkView(
            path, cache_mib=cache_mib, cache_ids=cache_ids, network_class=cls
        )

    @classmethod
    def from_trajectory_file(
        cls,
        path,
        *,
        dt=None,
        storage="standard",
        track_microstates=False,
        state_type="id",
        column=0,
        header=False,
        gap_token=None,
        block_size=262144,
    ):
        """Count trajectories in h5mtb, integer NPY, TXT, CSV or TSV files.

        Pass a path or an ordered sequence of paths. Separate runs never share
        an edge. For text, select 'label' explicitly to retain numeric names.
        """
        from ..io.trajectory import from_file

        return from_file(
            cls,
            path,
            dt=dt,
            storage=storage,
            track_microstates=track_microstates,
            state_type=state_type,
            column=column,
            header=header,
            gap_token=gap_token,
            block_size=block_size,
        )

    @signal(tags=["network"])
    @arg_digest()
    def add_visit(self, i: int | str, weight: int = 1) -> None:
        """Add a nonnegative integer count to state i alone, creating it if needed.

        Only a numeric ID can create a node. Explicit visits leave the edges
        and trajectory continuation unchanged.
        """
        self._graph.add_visit(i, weight)
        self._revision += 1

    @signal(tags=["network"])
    @arg_digest()
    def add_transition(self, i: int | str, j: int | str, weight: int = 1) -> None:
        """Add a nonnegative integer count to source i and edge (i, j).

        Create missing numeric endpoints and the directed edge. Labels must
        already exist. A self-loop increments its node once per transition.
        The last trajectory endpoint is preserved.
        """
        self._graph.add_transition(i, j, weight)
        self._revision += 1

    @signal(tags=["network"])
    @arg_digest()
    def add_trajectories(self, trajectories) -> None:
        """Count one or more independent trajectories using the same IDs and dt.

        The first observation always starts a new trajectory. Existing labels
        retain their IDs. New labels are registered across the entire batch.
        All inputs are validated before updating the graph in place.
        """
        self._graph.add_trajectories(*trajectories)
        self._revision += 1

    @signal(tags=["network"])
    @arg_digest()
    def extend_trajectory(self, trajectory) -> None:
        """Append new frames to the last trajectory using the same IDs and dt.

        The last previous frame and the first new frame contribute a transition
        unless either is a gap. Supply only new frames, without overlap.
        Labels follow the same rules as in add_trajectories. If no trajectory
        has been supplied yet, start the first one.
        """
        self._graph.extend_trajectory(*trajectory)
        self._revision += 1

    @signal(tags=["network"])
    @arg_digest(allow_groups=True)
    def group_nodes(
        self, nodes, *, new_id=None, new_ids=None, in_place: bool = True
    ) -> "TransitionNetwork | None":
        """Merge one group or several disjoint groups in one pass.

        Pass a flat sequence of IDs or labels with optional new_id, or a
        sequence of groups with optional new_ids (one per group). Each group
        keeps its first ID by default. A replacement must be a member of its
        group or a fresh ID. Surviving IDs retain their labels. Internal
        transitions become self-loops.

        By default, validate the entire edit, update this network in place
        and return None. With in_place=False, return an independent network
        and leave this one unchanged. An empty batch merges no nodes.
        """
        if new_id is not None:
            new_ids = [new_id]
        if in_place:
            self._graph.merge_groups(nodes, new_ids)
            self._revision += 1
            return None
        result = self._with_graph(self._graph.grouped_counts(nodes, new_ids))
        record_network()
        return result

    @signal(tags=["network"])
    @arg_digest()
    def remove_nodes(self, nodes) -> None:
        """Remove states and incident edges in place without bridging gaps.

        Subtract lost outgoing counts from surviving sources. Keep independent
        visits on those sources and the historical frame and trajectory counts.
        """
        self._graph.remove_nodes(nodes)
        self._revision += 1

    def _with_graph(self, graph, memo=None):
        result = type(self).__new__(type(self))
        result._graph = graph
        result._revision = 0
        result._dt = deepcopy(self._dt, memo)
        return result

    @classmethod
    def _from_graph(cls, graph, dt):
        """Publish a complete, validated import and record attribution once."""
        result = cls.__new__(cls)
        result._graph = graph
        result._revision = 0
        result._dt = dt
        record_network()
        return result

    def copy(self) -> "TransitionNetwork":
        """Return a deep copy, including the current trajectory endpoint."""
        return self._with_graph(self._graph.copy())

    @property
    def storage(self) -> str:
        """Current native storage mode."""
        return self._graph.storage

    @signal(tags=["network"])
    @arg_digest()
    def to_storage(self, storage: str) -> "TransitionNetwork":
        """Return an independent network in the requested storage mode.

        Preserve counts, labels, sampling interval, trajectory endpoint and
        any incoming index. Raise OverflowError if the graph does not fit.
        """
        result = self._with_graph(self._graph.to_storage(storage))
        record_network()
        return result

    def __copy__(self):
        return self.copy()

    def __deepcopy__(self, memo):
        result = self._with_graph(self._graph.copy(), memo)
        memo[id(self)] = result
        return result

    @property
    def dt(self):
        """Common sampling interval."""
        return self._dt

    @property
    def n_trajectories(self) -> int:
        """Number of input trajectories, before splitting at gaps."""
        return self._graph.n_trajectories

    @property
    def n_frames(self) -> int:
        """Valid trajectory frames, including endpoints and excluding manual updates."""
        return self._graph.n_frames

    @property
    def n_visits(self) -> int:
        """Total node weight, including source visits and independent visits."""
        return self._graph.n_visits

    @property
    def n_transitions(self) -> int:
        """Total edge weight, including self-loops and manual transitions."""
        return self._graph.n_transitions

    @property
    def n_nodes(self) -> int:
        """Number of states currently in the network."""
        return self._graph.n_nodes

    @property
    def n_edges(self) -> int:
        """Number of distinct directed edges."""
        return self._graph.n_edges

    @property
    def original_ids(self) -> tuple[int, ...]:
        """Current public IDs in first-observation order, indexed by compact index."""
        return tuple(self._graph.original_ids)

    @property
    def labels(self) -> dict[int, str]:
        """Return a snapshot of the labeled nodes, keyed by public ID."""
        return self._graph.labels

    @signal(tags=["network"])
    @arg_digest()
    def set_label(self, node: int | str, label: str) -> None:
        """Assign or replace a known node's unique, case-sensitive label.

        A label must contain at least one non-whitespace character.
        Assigning another node's label raises ValueError without changing either.
        """
        self._graph.set_label(node, label)

    def get_label(self, node: int | str) -> str | None:
        """Return a known node's label, or None if it has no label."""
        return self._graph.get_label(node_reference(node, "node"))

    def get_id(self, label: str) -> int:
        """Resolve an exact label to a public integer ID or raise KeyError."""
        return self._graph.get_id(digest_label(label))

    @signal(tags=["network"])
    @arg_digest()
    def remove_label(self, node: int | str) -> None:
        """Remove the label, if present, from a known node."""
        self._graph.remove_label(node)

    def clear_labels(self) -> None:
        """Release both label indexes while keeping every node and count."""
        self._graph.clear_labels()

    @property
    def node_weights(self) -> dict[int, int]:
        """Visit counts by original state ID, including zero-weight destinations."""
        return self._graph.node_weights

    @property
    def edge_weights(self) -> dict[tuple[int, int], int]:
        """Transition counts keyed by (source, target) state IDs."""
        return self._graph.edge_weights

    def node_weight(self, state: int | str) -> int:
        """Return the visit count for one known state ID or label."""
        return self._graph.node_weight(node_reference(state, "state"))

    def edge_weight(self, source: int | str, target: int | str) -> int:
        """Return the transition count, or zero for an absent edge between known IDs."""
        return self._graph.edge_weight(
            node_reference(source, "source"), node_reference(target, "target")
        )

    def get_node_weights(self, nodes=None):
        """Return uint64 weights in input order, or in graph order for all nodes."""
        return self._graph.select_nodes(None if nodes is None else node_ids(nodes))

    def get_edge_weights(self, sources, targets):
        """Return one uint64 weight per aligned pair, including duplicates.

        An absent edge between known nodes contributes zero. Unknown IDs or
        labels raise KeyError. Both input sequences must have the same length.
        """
        return self._graph.select_edges(*edge_pairs(sources, targets))

    def get_node_probabilities(self, nodes=None):
        """Selected visit fractions. Return NaN where total visits are zero."""
        return probabilities(self.get_node_weights(nodes), self.n_visits)

    def get_transition_probabilities(self, sources, targets):
        """Return P(target | source) per pair, or NaN for zero outgoing strength."""
        return self._graph.select_probabilities(*edge_pairs(sources, targets))

    def _blocks(self, reader, length, size):
        revision = self._revision
        for start, stop in ranges(length, check_size(size)):
            if revision != self._revision:
                raise RuntimeError("Network changed during iteration")
            yield reader(start, stop)

    def iter_node_blocks(self, *, block_size=BLOCK):
        """Yield independent arrays of public IDs and uint64 weights in row order."""
        yield from self._blocks(self._graph.node_block, self.n_nodes, block_size)

    def iter_edge_blocks(self, *, block_size=BLOCK):
        """Yield source IDs, target IDs and uint64 counts in native edge order."""
        yield from self._blocks(self._graph.edge_block, self.n_edges, block_size)

    def _records(self, blocks):
        revision = self._revision
        for block in blocks:
            for record in zip(*(column.tolist() for column in block), strict=True):
                if revision != self._revision:
                    raise RuntimeError("Network changed during iteration")
                yield record

    def iter_nodes(self, *, block_size=BLOCK):
        """Yield (node ID, weight) pairs. Avoid editing counts during iteration."""
        yield from self._records(self.iter_node_blocks(block_size=block_size))

    def iter_edges(self, *, block_size=BLOCK):
        """Yield (source ID, target ID, weight) triples, including zero counts."""
        yield from self._records(self.iter_edge_blocks(block_size=block_size))

    def heaviest_node(self, nodes=None) -> int | None:
        """Return the heaviest ID in a selection or the whole network.

        Ties favor smaller IDs. An empty selection or graph returns None.
        """
        return self._graph.heaviest_node(None if nodes is None else node_ids(nodes))

    def nodes_by_weight(self, nodes=None) -> list[int]:
        """Sort selected IDs or all nodes by decreasing weight, then increasing ID."""
        return self._graph.nodes_by_weight(None if nodes is None else node_ids(nodes))

    def ascent_candidates(self):
        """Return an int64 NumPy array of candidate IDs in original_ids order.

        Select each source's heaviest positive non-self edge, breaking ties by smaller
        target ID. Return that target only if its node weight is strictly
        greater than the source weight. Otherwise return the source itself.
        This single sweep does not retry other edges or assign basins.
        """
        return self._graph.ascent_candidates()

    def heaviest_out_edge(
        self, source: int | str, *, include_self: bool = True
    ) -> tuple[int, int] | None:
        """Return (target, count) for the heaviest outgoing edge, or None.

        Ties favor the smaller target ID. Set include_self=False to skip loops.
        """
        return self._graph.heaviest_out_edge(
            node_reference(source, "source"), boolean(include_self, "include_self")
        )

    def out_neighbors_by_weight(
        self, source: int | str, *, include_self: bool = True
    ) -> list[int]:
        """List targets by decreasing outgoing edge weight, then increasing ID."""
        return self._graph.out_neighbors_by_weight(
            node_reference(source, "source"), boolean(include_self, "include_self")
        )

    def out_edges(self, source: int | str) -> dict[int, int]:
        """Return counts by target ID for a source ID or label."""
        return self._graph.out_edges(node_reference(source, "source"))

    def in_edges(self, target: int | str) -> dict[int, int]:
        """Return counts by source ID, building the incoming index on first use."""
        return self._graph.in_edges(node_reference(target, "target"))

    @property
    def has_incoming_index(self) -> bool:
        """Whether incoming neighbors are currently indexed."""
        return self._graph.has_incoming_index

    def build_incoming_index(self) -> None:
        """Prepare incoming queries in linear time unless already indexed."""
        self._graph.build_incoming_index()

    def drop_incoming_index(self) -> None:
        """Release the optional incoming index while preserving all counts."""
        self._graph.drop_incoming_index()

    @property
    def node_probabilities(self) -> dict[int, float]:
        """Normalize node weights by n_visits. Return an empty dict if it is zero."""
        return self._graph.node_probabilities

    @property
    def transition_probabilities(self) -> dict[tuple[int, int], float]:
        """Conditional probabilities P(target | source) on observed edges.

        Each denominator is the sum of outgoing edge weights. Sources with
        zero outgoing weight contribute no entries.
        """
        return self._graph.transition_probabilities

    def __repr__(self) -> str:
        # Diagnostic tools can inspect the receiver before validation finishes.
        if not hasattr(self, "_graph"):
            return "TransitionNetwork(uninitialized)"
        return (
            f"TransitionNetwork(n_nodes={self.n_nodes}, n_edges={self.n_edges}, "
            f"n_trajectories={self.n_trajectories}, dt={self.dt!r}, "
            f"storage={self.storage!r})"
        )
