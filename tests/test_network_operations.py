from copy import copy, deepcopy

import numpy as np
import pytest

from metabasis import ArgumentError, TransitionNetwork


def assert_same_counts(actual, expected):
    assert actual.original_ids == expected.original_ids
    assert actual.node_weights == expected.node_weights
    assert actual.edge_weights == expected.edge_weights
    assert actual.n_nodes == expected.n_nodes
    assert actual.n_edges == expected.n_edges
    assert actual.n_visits == expected.n_visits == sum(actual.node_weights.values())
    assert (
        actual.n_transitions
        == expected.n_transitions
        == sum(actual.edge_weights.values())
    )
    assert actual.transition_probabilities == expected.transition_probabilities
    assert actual.node_probabilities == expected.node_probabilities
    for i in expected.original_ids:
        assert actual.out_edges(i) == expected.out_edges(i)
        assert actual.in_edges(i) == {
            j: w for (j, k), w in expected.edge_weights.items() if k == i
        }


def test_grouping_matches_relabeling_before_counting():
    net = TransitionNetwork([0, 1, 2, 2, 3, 2, 1, 2])
    net.build_incoming_index()
    assert net.group_nodes([0, 1]) is None
    assert not net.has_incoming_index
    assert_same_counts(net, TransitionNetwork([0, 0, 2, 2, 3, 2, 0, 2]))
    assert net.node_weights == {0: 3, 2: 3, 3: 1}
    assert net.out_edges(0) == {0: 1, 2: 2}
    assert net.in_edges(0) == {0: 1, 2: 1}


@pytest.mark.parametrize("new_id", [7, 3, 2**63 - 1])
def test_grouping_maps_both_ends_and_continuation(new_id):
    net = TransitionNetwork([7, 3, 7, 7, 2, 3, 2, 7, 3])
    net.add_visit(7, 2)
    net.add_visit(3, 4)
    net.add_transition(3, 11, 0)
    net.group_nodes(np.array([3, 7]), new_id=new_id)
    assert net.original_ids == (new_id, 2, 11)
    assert net.node_weights == {new_id: 12, 2: 2, 11: 0}
    assert net.out_edges(new_id) == {new_id: 4, 2: 2, 11: 0}
    assert net.out_edges(2) == {new_id: 2}
    assert (net.n_frames, net.n_trajectories) == (9, 1)
    net.extend_trajectory([2])
    assert net.edge_weight(new_id, 2) == 3
    assert net.n_visits == 15


def test_single_group_can_return_an_independent_network():
    source = TransitionNetwork(["a", "b", "c", "b"])
    source.build_incoming_index()
    result = source.group_nodes(nodes=["a", 1], new_id="b", in_place=False)
    assert source.has_incoming_index
    assert source.labels == {0: "a", 1: "b", 2: "c"}
    assert result.labels == {1: "b", 2: "c"}
    assert_same_counts(result, TransitionNetwork([1, 1, 2, 1]))
    result.extend_trajectory(["b"])
    assert result.edge_weight("b", "b") == 2
    assert source.edge_weight("b", "b") == 0


def test_independent_batch_uses_first_member_by_default():
    source = TransitionNetwork([[8, 1, 2, 4], [1, -1, 5, 8]], dt="2 ps")
    source.build_incoming_index()
    grouped = source.group_nodes([[1, 8], [4, 2]], in_place=False)
    assert source.has_incoming_index and not grouped.has_incoming_index
    assert grouped.dt == source.dt
    assert (grouped.n_frames, grouped.n_trajectories) == (7, 2)
    assert_same_counts(grouped, TransitionNetwork([[1, 1, 4, 4], [1, -1, 5, 1]]))
    grouped.extend_trajectory([4])
    assert grouped.edge_weight(1, 4) == 2
    source.extend_trajectory([4])
    assert source.edge_weight(8, 4) == 1
    assert source.original_ids == (8, 1, 2, 4, 5)


def test_remove_incident_counts_once_and_keep_independent_visits():
    net = TransitionNetwork([1, 2, 2, 3, 2, 4, 1, 4])
    net.add_transition(1, 3, 6)
    net.add_transition(4, 3, 2)
    net.add_visit(1, 8)
    net.add_visit(2, 13)
    net.build_incoming_index()
    net.remove_nodes([2, 3, 2])
    assert not net.has_incoming_index
    assert net.node_weights == {1: 9, 4: 1}
    assert net.edge_weights == {(1, 4): 1, (4, 1): 1}
    assert (net.n_visits, net.n_transitions) == (10, 2)
    assert (net.n_frames, net.n_trajectories) == (8, 1)
    assert net.in_edges(4) == {1: 1}
    net.extend_trajectory([1])
    assert net.edge_weight(4, 1) == 2
    net.remove_nodes([1])
    assert net.node_weights == {4: 0}
    net.extend_trajectory([9])
    assert net.edge_weights == {}
    net.remove_nodes([4, 9])
    assert not net.n_visits and not net.n_nodes and not net.n_edges
    net.extend_trajectory([4, 1])
    assert net.edge_weights == {(4, 1): 1}


def test_direct_counting_matches_random_grouping_and_removal():
    rng = np.random.default_rng(2026)
    rows = rng.integers(-1, 36, size=(5, 2400))
    groups = [[1, 7, 11, 16], [0, 12, 33], [4, 21]]
    labels = np.array([100, 200, 21], dtype=np.int64)
    source = TransitionNetwork(rows)
    net = source.group_nodes(groups, new_ids=labels, in_place=False)
    edited = source.copy()
    for group, label in zip(groups, labels, strict=True):
        edited.group_nodes(group, new_id=label)
    mapped = rows.copy()
    for group, label in zip(groups, labels, strict=True):
        mapped[np.isin(rows, group)] = label
    assert_same_counts(net, TransitionNetwork(mapped))
    assert_same_counts(edited, net)
    removed = [100, 22, 25, 21, 17]
    net.remove_nodes(removed)
    mapped[np.isin(mapped, removed)] = -1
    assert_same_counts(net, TransitionNetwork(mapped))
    assert net.n_frames == source.n_frames
    for (i, j), count in net.edge_weights.items():
        assert net.edge_weight(i, j) == count
    net.add_trajectories(mapped)
    assert_same_counts(net, TransitionNetwork(np.vstack([mapped, mapped])))


def test_array_selection_and_edits_on_noncontiguous_ids():
    net = TransitionNetwork([1, 2, 3, 2, 4, 5, 6, 1])
    selection = np.arange(6, 0, -1, dtype=np.uint32)[::-2]
    assert net.nodes_by_weight(selection) == [1, 3, 5]
    assert net.heaviest_node(np.array([5, 3, 2, 1])[::-1]) == 2
    net.remove_nodes(selection)
    assert net.node_weights == {2: 1, 4: 0, 6: 0}
    grouped = net.group_nodes(np.array([[2, 4]], dtype=np.int32), in_place=False)
    assert grouped.edge_weights == {(2, 2): 1}


def test_edit_and_regrow_outgoing_lists_across_both_thresholds():
    hub = 2**63 - 1
    net = TransitionNetwork([hub])
    net.set_label(hub, "hub")
    weight = 2**33
    for target in range(9):
        net.add_transition("hub", target, weight)
        assert net.in_edges(target) == {hub: weight}
    net.add_transition(0, "hub", 3)
    copy = net.copy()
    net.group_nodes([0, 1])
    net.remove_nodes([2])
    expected = {0: 2 * weight, **dict.fromkeys(range(3, 9), weight)}
    assert net.out_edges("hub") == expected
    assert net.in_edges("hub") == {0: 3}
    assert net.node_weight("hub") == 8 * weight
    for target in (1, 2, 9):
        net.add_transition("hub", target, 0)
        expected[target] = 0
        net.add_transition("hub", 0)
        expected[0] += 1
        assert net.out_edges("hub") == expected
        assert net.in_edges(0) == {hub: expected[0]}
        assert net.in_edges(target) == {hub: 0}
    assert copy.out_edges("hub") == dict.fromkeys(range(9), weight)


def test_large_integer_weights_are_exact_during_edits():
    net = TransitionNetwork()
    limit = 2**64 - 1
    net.add_transition(0, 1, limit - 4)
    net.add_transition(1, 0, 2)
    net.add_visit(1, 2)
    combined = net.group_nodes([[0, 1]], in_place=False)
    assert combined.node_weight(0) == limit
    assert combined.edge_weight(0, 0) == limit - 2
    net.remove_nodes([0])
    assert net.node_weights == {1: 2}
    assert net.n_visits == 2
    assert net.n_transitions == 0


@pytest.mark.parametrize("copier", [copy, deepcopy, TransitionNetwork.copy])
def test_independent_copy_including_counts_units_index_and_endpoint(copier):
    net = TransitionNetwork([8, 9], dt="0.2 ns")
    net.add_visit(9, 3)
    net.build_incoming_index()
    other = copier(net)
    assert other.dt == net.dt
    assert other.has_incoming_index
    assert_same_counts(other, net)
    other.drop_incoming_index()
    assert net.has_incoming_index
    other.extend_trajectory([8])
    other.add_visit(9)
    net.extend_trajectory([10])
    assert other.node_weights == {8: 1, 9: 5}
    assert other.edge_weights == {(8, 9): 1, (9, 8): 1}
    assert net.node_weights == {8: 1, 9: 4, 10: 0}
    assert net.edge_weights == {(8, 9): 1, (9, 10): 1}


def test_invalid_edits_preserve_index_counts_and_last_endpoint():
    net = TransitionNetwork([1, 2, 3, 4])
    net.build_incoming_index()
    for action in [
        lambda: net.group_nodes([], new_id=5),
        lambda: net.group_nodes([1, 2], new_id=3),
        lambda: net.group_nodes([2, 1, 2]),
        lambda: net.group_nodes([[1, 2], [2, 3]], in_place=False),
        lambda: net.group_nodes([[1, 2], [3]], new_ids=[8, 8], in_place=False),
        lambda: net.group_nodes([[1, 2]], new_ids=[8, 9], in_place=False),
        lambda: net.group_nodes([[1, 2], []], in_place=False),
    ]:
        with pytest.raises(ValueError):
            action()
    with pytest.raises(KeyError):
        net.remove_nodes([1, 40])
    with pytest.raises(KeyError):
        net.group_nodes([2, 40])
    assert net.has_incoming_index
    net.extend_trajectory([3])
    assert_same_counts(net, TransitionNetwork([1, 2, 3, 4, 3]))


@pytest.mark.parametrize("bad", [[-1], [True], [0.5], [2**63], "1"])
def test_invalid_node_selections(bad):
    net = TransitionNetwork([1, 2])
    for method in [
        net.group_nodes,
        net.remove_nodes,
        net.heaviest_node,
        net.nodes_by_weight,
    ]:
        with pytest.raises(ArgumentError):
            method(bad)
    with pytest.raises(ArgumentError):
        net.group_nodes([[2], bad], in_place=False)
    assert net.original_ids == (1, 2)


def test_only_grouping_accepts_nested_selections():
    net = TransitionNetwork([1, 2])
    for method in (net.remove_nodes, net.heaviest_node, net.nodes_by_weight):
        with pytest.raises(ArgumentError):
            method([[1]])
    assert net.group_nodes([[1]], new_ids=[3], in_place=True) is None
    assert net.edge_weights == {(3, 2): 1}


@pytest.mark.parametrize("in_place", [True, False])
@pytest.mark.parametrize(
    "nodes, kwargs",
    [
        ([1, 2], {"new_ids": [5]}),
        ([[1, 2]], {"new_id": 5}),
        ([1, 2], {"new_id": 5, "new_ids": [5]}),
        ([[1, 2]], {"new_id": 5, "new_ids": [5]}),
        ([1, [2]], {}),
        ([[1], 2], {}),
        ([[[1]]], {}),
        (np.array(1), {}),
        (np.ma.array([[1, 2]], mask=[[False, True]]), {}),
    ],
)
def test_invalid_group_shapes_and_representatives_are_atomic(nodes, kwargs, in_place):
    net = TransitionNetwork([1, 2])
    net.build_incoming_index()
    with pytest.raises(ArgumentError):
        net.group_nodes(nodes, in_place=in_place, **kwargs)
    assert net.has_incoming_index
    assert net.edge_weights == {(1, 2): 1}


@pytest.mark.parametrize("bad", [None, 0, 1, "False", []])
def test_in_place_requires_a_boolean(bad):
    net = TransitionNetwork([1, 2])
    with pytest.raises(ArgumentError):
        net.group_nodes([1, 2], in_place=bad)
    assert net.edge_weights == {(1, 2): 1}


def test_empty_batch_respects_in_place():
    net = TransitionNetwork([1, 2])
    net.build_incoming_index()
    assert net.group_nodes([]) is None
    other = net.group_nodes([], in_place=np.bool_(False))
    assert net.has_incoming_index
    assert_same_counts(other, net)
    other.add_visit(1)
    assert net.node_weight(1) == 1


def test_incoming_index_lifecycle():
    net = TransitionNetwork()
    assert not net.has_incoming_index
    net.build_incoming_index()
    assert net.has_incoming_index
    net.add_visit(8)
    assert not net.has_incoming_index
    assert net.in_edges(8) == {}
    net.add_transition(8, 8)
    assert not net.has_incoming_index
    assert net.in_edges(8) == {8: 1}
    net.add_transition(8, 8, 2)
    net.add_visit(8)
    net.add_trajectories([8, 8])
    assert net.has_incoming_index and net.in_edges(8) == {8: 4}
    net.extend_trajectory([3])
    assert not net.has_incoming_index
    net.build_incoming_index()
    net.add_transition(3, 8, 0)
    assert not net.has_incoming_index
    assert net.in_edges(8) == {8: 4, 3: 0}
    net.drop_incoming_index()
    net.drop_incoming_index()
    with pytest.raises(KeyError):
        net.in_edges(1234)
    assert not net.has_incoming_index
    assert net.in_edges(3) == {8: 1}


def test_weight_queries_include_zero_weights_and_break_ties_by_id():
    net = TransitionNetwork()
    assert net.heaviest_node() is None
    assert net.nodes_by_weight() == []
    net.add_transition(20, 9, 5)
    net.add_transition(20, 4, 5)
    net.add_transition(20, 20, 7)
    net.add_transition(20, 1, 0)
    net.add_visit(9, 17)
    net.add_visit(1, 2)
    assert net.heaviest_node() == 9
    assert net.heaviest_node([1, 20]) == 20
    assert net.heaviest_node([]) is None
    assert net.nodes_by_weight() == [9, 20, 1, 4]
    assert net.nodes_by_weight(np.array([4, 20, 9])) == [9, 20, 4]
    assert net.heaviest_out_edge(20) == (20, 7)
    assert net.heaviest_out_edge(20, include_self=False) == (4, 5)
    assert net.out_neighbors_by_weight(20) == [20, 4, 9, 1]
    assert net.out_neighbors_by_weight(20, include_self=False) == [4, 9, 1]
    assert net.heaviest_out_edge(4) is None
    assert net.out_neighbors_by_weight(4) == []
    net.add_transition(4, 4, 0)
    assert net.heaviest_out_edge(4) == (4, 0)
    assert net.heaviest_out_edge(4, include_self=False) is None
    assert not net.has_incoming_index
    for query in (net.heaviest_node, net.nodes_by_weight):
        with pytest.raises(KeyError):
            query([1, 100])
    for query in (net.heaviest_out_edge, net.out_neighbors_by_weight):
        with pytest.raises(KeyError):
            query(100)


@pytest.mark.parametrize("storage", ["compact", "standard", "large"])
def test_multiple_groups_in_place_preserve_labels_counts_and_endpoint(storage):
    high = 2**63 - 1
    net = TransitionNetwork(
        [high, 2, 7, 2, 8, 9, 4, high, 7, 9, 9, 8, 2],
        dt="2 ps",
        storage=storage,
    )
    net.set_label(high, "high")
    net.set_label(2, "two")
    net.set_label(9, "nine")
    net.add_visit(7, 2**32)
    net.add_transition(4, 7, 0)
    net.build_incoming_index()
    groups = [["two", "high"], [7, 8], [4, "nine"]]
    ids = ["high", 17, "nine"]
    expected = net.group_nodes(groups, new_ids=ids, in_place=False)
    assert net.group_nodes(groups, new_ids=ids) is None
    assert not net.has_incoming_index
    assert net.storage == storage and net.dt == expected.dt
    assert net.labels == {high: "high", 9: "nine"}
    assert net.original_ids == (high, 17, 9)
    assert net.n_trajectories == 1 and net.n_frames == 13
    assert_same_counts(net, expected)
    net.extend_trajectory([17])
    expected.extend_trajectory([17])
    assert_same_counts(net, expected)
    assert net.edge_weight("high", 17) == 4


def test_in_place_groups_validate_all_members_before_mutation():
    net = TransitionNetwork(["a", "b", "c", "d"])
    net.build_incoming_index()
    source = net.copy()
    for groups, ids in [
        ([[0, 1], [1, 2]], None),
        ([[0, 1], [2, 3]], [10, 10]),
        ([[0, 1], [2, 3]], [2, 0]),
        ([[0, 1], []], None),
        ([[0, 1]], [5, 6]),
        ([], [2]),
    ]:
        with pytest.raises(ValueError):
            net.group_nodes(groups, new_ids=ids)
    with pytest.raises(KeyError):
        net.group_nodes([["a", "b"], [2, "absent"]])
    assert net.has_incoming_index and net.labels == source.labels
    assert_same_counts(net, source)
    net.extend_trajectory(["a"])
    assert net.edge_weight("d", "a") == 1


def test_in_place_numpy_groups_and_default_representatives():
    net = TransitionNetwork(np.arange(40_000, dtype=np.int32))
    groups = np.arange(40_000, dtype=np.int64).reshape(-1, 2)[:, ::-1]
    net.group_nodes(groups)
    assert net.original_ids == tuple(range(1, 40_000, 2))
    assert net.n_visits == 39_999
    assert net.out_edges(1) == {1: 1, 3: 1}
    assert net.out_edges(39_999) == {39_999: 1}


@pytest.mark.parametrize("storage", ["compact", "standard", "large"])
def test_ascent_candidates_are_one_step_in_public_id_order(storage):
    net = TransitionNetwork(storage=storage)
    assert net.ascent_candidates().size == 0
    high = 2**63 - 1
    net.add_transition(4, 4, 10)
    net.add_transition(4, high, 3)
    net.add_transition(4, 1, 3)
    net.add_visit(1, 17)
    net.add_visit(high, 100)
    net.add_transition(8, 9, 4)
    net.add_transition(8, high, 1)
    net.add_visit(9, 5)
    net.add_transition(0, high, 0)
    assert net.original_ids == (4, high, 1, 8, 9, 0)
    # Ties resolve by ID. An equal-weight destination does not trigger a retry.
    candidates = net.ascent_candidates()
    assert candidates.dtype == np.int64
    # A structural edge with zero observations cannot support a kinetic step.
    assert net.heaviest_out_edge(0) == (high, 0)
    assert candidates.tolist() == [1, high, 1, 8, 9, 0]
    net.add_transition(0, high)
    assert net.ascent_candidates()[-1] == high
    candidates[0] = 0
    assert net.ascent_candidates()[0] == 1
    assert not net.has_incoming_index
