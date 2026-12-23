"""Storage profiles preserve graph semantics and reject unrepresentable counts."""

from copy import deepcopy

import numpy as np
import pytest

from metabasis import ArgumentError, TransitionNetwork

MODES = ("compact", "standard", "large")
MAX_EDGE = 2**32 - 1
MAX_ID = 2**63 - 1


def snapshot(net):
    return (
        net.original_ids,
        net.labels,
        net.node_weights,
        net.edge_weights,
        net.n_frames,
        net.n_trajectories,
        net.n_visits,
        net.n_transitions,
        net.has_incoming_index,
    )


def test_default_and_read_only_storage():
    net = TransitionNetwork()
    assert net.storage == "standard"
    net.add_transition(MAX_ID, 1, 2**64 - 1)
    assert net.edge_weight(MAX_ID, 1) == 2**64 - 1
    with pytest.raises(AttributeError):
        net.storage = "compact"


@pytest.mark.parametrize("bad", ["", "Compact", "auto", None, 32, [], True])
def test_invalid_storage(bad):
    with pytest.raises(ArgumentError):
        TransitionNetwork(storage=bad)
    with pytest.raises(ArgumentError):
        TransitionNetwork().to_storage(bad)


@pytest.mark.parametrize("source", MODES)
@pytest.mark.parametrize("target", MODES)
def test_conversion_preserves_counts_labels_indices_and_continuation(source, target):
    net = TransitionNetwork([MAX_ID, "tail"], dt="2 ps", storage=source)
    for i in range(1, 16):
        net.add_transition(MAX_ID, i, i)
    net.add_transition(MAX_ID, MAX_ID, MAX_EDGE)
    net.add_transition(6, "tail", 0)
    net.add_visit("tail", MAX_EDGE + 5)
    net.build_incoming_index()
    before = snapshot(net)
    other = net.to_storage(target)
    assert other.storage == target and net.storage == source
    assert other.dt == net.dt
    assert snapshot(other) == before
    assert other.transition_probabilities == net.transition_probabilities
    assert other.node_probabilities == net.node_probabilities
    assert other.heaviest_out_edge(MAX_ID) == (MAX_ID, MAX_EDGE)
    assert other.heaviest_out_edge(MAX_ID, include_self=False) == (15, 15)
    assert other.out_neighbors_by_weight(MAX_ID) == net.out_neighbors_by_weight(MAX_ID)
    assert other.nodes_by_weight() == net.nodes_by_weight()
    assert other.in_edges("tail") == {MAX_ID: 1, 6: 0}
    other.add_transition(MAX_ID, 15, 3)
    assert other.in_edges(15) == {MAX_ID: 18}
    other.extend_trajectory(["tail", MAX_ID])
    assert other.out_edges("tail") == {0: 1, MAX_ID: 1}
    other.set_label("tail", "renamed")
    other.remove_nodes([1, 2])
    assert snapshot(net) == before
    net.extend_trajectory([3])
    assert net.edge_weight("tail", 3) == 1


@pytest.mark.parametrize("mode", MODES)
def test_profile_survives_repeated_states_copy_and_edits(mode):
    net = TransitionNetwork(storage=mode)
    net.extend_trajectory(np.full(65_540, MAX_ID, dtype=np.int64))
    net.add_trajectories([["a", "a", -1, "a", "b"], ["b", "a"]])
    assert net.edge_weight(MAX_ID, MAX_ID) == 65_539
    assert not net.to_storage("standard").has_incoming_index
    grouped = net.group_nodes([["a", "b"]], in_place=False)
    edited = deepcopy(net)
    edited.group_nodes(["a", "b"])
    assert grouped.storage == edited.storage == mode
    assert snapshot(edited) == snapshot(grouped)
    assert grouped.edge_weight("a", "a") == 3
    grouped.remove_nodes([MAX_ID])
    assert grouped.n_visits == grouped.n_transitions == 3
    assert net.n_nodes == 3


def test_compact_limits_each_edge_independently():
    net = TransitionNetwork(storage="compact")
    net.add_transition(0, 1, MAX_EDGE)
    net.add_transition(0, 2, MAX_EDGE)
    net.add_visit(0, MAX_EDGE + 1)
    assert net.node_weight(0) == net.n_visits == 3 * MAX_EDGE + 1
    assert net.n_transitions == 2 * MAX_EDGE
    assert net.transition_probabilities == {(0, 1): 0.5, (0, 2): 0.5}
    net.add_transition(0, 1, 0)
    net.build_incoming_index()
    before = snapshot(net)
    with pytest.raises(OverflowError):
        net.add_transition(0, 1)
    with pytest.raises(OverflowError):
        net.add_transition(3, 4, MAX_EDGE + 1)
    assert snapshot(net) == before


def test_overflow_rejects_full_batch_including_new_labels_and_preserves_endpoint():
    net = TransitionNetwork(["open"], storage="compact")
    net.add_transition(0, 8, MAX_EDGE - 1)
    net.build_incoming_index()
    before = snapshot(net)
    with pytest.raises(OverflowError):
        net.add_trajectories([["new", 7], [0, 8], ["open", 8]])
    with pytest.raises(OverflowError):
        net.extend_trajectory([8, "open", 8])
    assert snapshot(net) == before
    net.extend_trajectory([8])
    assert net.edge_weight("open", 8) == MAX_EDGE
    net.add_trajectories([["open"], [8], ["open", -1, 8]])
    assert net.edge_weight("open", 8) == MAX_EDGE
    assert net.labels == {0: "open"}


def test_compact_loop_overflow_across_chunks_and_gaps():
    net = TransitionNetwork([7], storage="compact")
    net.add_transition(7, 7, MAX_EDGE - 65_536)
    before = snapshot(net)
    frames = np.full(65_537, 7, dtype=np.int64)
    with pytest.raises(OverflowError):
        net.extend_trajectory(frames)
    assert snapshot(net) == before
    net.add_trajectories(frames)
    assert net.edge_weight(7, 7) == MAX_EDGE
    net.extend_trajectory([-1, 7])


@pytest.mark.parametrize("mode", ["standard", "large"])
def test_widen_before_merging_and_reject_narrowing(mode):
    net = TransitionNetwork(["a"], storage="compact")
    net.add_transition("a", 5, 3_000_000_000)
    net.add_transition(4, 5, 2_000_000_000)
    net.build_incoming_index()
    before = snapshot(net)
    with pytest.raises(OverflowError):
        net.group_nodes(["a", 4], new_id=9)
    with pytest.raises(OverflowError):
        net.group_nodes([["a", 4]], in_place=False)
    assert snapshot(net) == before
    wide = net.to_storage(mode)
    wide.group_nodes(["a", 4], new_id=9)
    assert wide.edge_weights == {(9, 5): 5_000_000_000}
    with pytest.raises(OverflowError):
        wide.to_storage("compact")
    wide.extend_trajectory([5])
    assert wide.edge_weight(9, 5) == 5_000_000_001
    assert snapshot(net) == before


def test_grouped_detects_collisions_on_both_ends_and_updates_maximum():
    net = TransitionNetwork(storage="compact")
    net.add_transition(10, 20, MAX_EDGE - 1)
    net.add_transition(11, 21, 2)
    net.add_transition(11, 20, 1)
    with pytest.raises(OverflowError):
        net.group_nodes([[10, 11], [20, 21]], new_ids=[30, 40], in_place=False)
    grouped = net.group_nodes([[10, 11]], new_ids=[30], in_place=False)
    net.group_nodes([10, 11], new_id=30)
    for result in (net, grouped):
        assert result.out_edges(30) == {20: MAX_EDGE, 21: 2}
        with pytest.raises(OverflowError):
            result.add_trajectories([30, 20])
        result.remove_nodes([20])
        result.add_transition(30, 21, MAX_EDGE - 2)
        assert result.edge_weight(30, 21) == MAX_EDGE


def test_compact_rejects_overflow_of_a_later_group_in_place():
    net = TransitionNetwork(["a", "b"], storage="compact")
    net.add_transition(10, 20, MAX_EDGE)
    net.add_transition(11, 21, 1)
    net.build_incoming_index()
    before = snapshot(net)
    with pytest.raises(OverflowError):
        net.group_nodes([["a", "b"], [10, 11], [20, 21]])
    assert snapshot(net) == before
    net.extend_trajectory(["a"])
    assert net.edge_weight("b", "a") == 1
