from copy import deepcopy

import numpy as np
import pytest

from metabasis import ArgumentError, TransitionNetwork


@pytest.mark.parametrize("make_row", [list, tuple, np.array])
def test_label_trajectory_matches_first_seen_integer_encoding(make_row):
    net = TransitionNetwork(make_row(["a", "b", "b", "d"]))
    reference = TransitionNetwork([0, 1, 1, 2])
    assert net.labels == {0: "a", 1: "b", 2: "d"}
    assert net.original_ids == reference.original_ids
    assert net.node_weights == reference.node_weights
    assert net.edge_weights == reference.edge_weights
    assert net.edge_weight("b", "b") == 1
    assert net.node_weight("d") == 0
    assert (net.n_frames, net.n_visits, net.n_transitions) == (4, 3, 3)


def test_label_dictionary_spans_rows_and_blocks_but_respects_boundaries():
    net = TransitionNetwork([["α", "β"], ["α", "α", "γ"]])
    assert net.labels == {0: "α", 1: "β", 2: "γ"}
    assert net.edge_weight("β", "α") == 0
    net.extend_trajectory(["β", -1, "Δ"])
    assert net.edge_weight("γ", "β") == 1
    assert net.edge_weight("β", "Δ") == 0
    net.add_trajectories(np.array([["α", "Δ"], ["β", "α"]])[:, ::-1])
    assert net.labels == {0: "α", 1: "β", 2: "γ", 3: "Δ"}
    assert net.n_trajectories == 4
    assert net.n_frames == 11
    assert net.edge_weights == {(0, 1): 2, (0, 0): 1, (0, 2): 1, (2, 1): 1, (3, 0): 1}


def test_explicit_ids_across_all_rows_are_reserved_before_label_assignment():
    largest = 2**63 - 1
    net = TransitionNetwork([["0", "a", -1, "-1"], [0, 2, largest, "a"]])
    assert net.labels == {1: "0", 3: "a", 4: "-1"}
    assert net.original_ids == (1, 3, 4, 0, 2, largest)
    assert net.node_weight("-1") == 0
    assert net.edge_weight("0", "a") == 1
    assert net.edge_weight(largest, "a") == 1
    net.extend_trajectory(np.array([0, "b", 5], dtype=object))
    assert net.get_id("b") == 6
    assert net.edge_weight("a", 0) == 1
    assert net.edge_weight(0, "b") == net.edge_weight("b", 5) == 1


def test_trajectory_reuses_manual_labels_and_updates_incoming_index():
    net = TransitionNetwork([42, 73, 42])
    net.set_label(42, "a")
    net.set_label(73, "b")
    net.build_incoming_index()
    net.extend_trajectory(["b", "a"])
    assert net.has_incoming_index and net.in_edges("b") == {42: 2}
    net.add_trajectories(["b", "c"])
    assert not net.has_incoming_index
    assert net.labels == {42: "a", 73: "b", 0: "c"}
    net.remove_nodes(["c"])
    net.extend_trajectory(["z"])
    assert net.get_id("z") == 0
    with pytest.raises(KeyError):
        net.get_id("c")


def test_labeled_stream_across_native_chunk_boundary_and_after_gap():
    net = TransitionNetwork()
    net.extend_trajectory(["b"] * 65_536 + ["a", -1])
    net.extend_trajectory(["z"])
    assert net.n_trajectories == 1
    assert net.n_frames == 65_538
    assert net.edge_weights == {(0, 0): 65_535, (0, 1): 1}
    assert net.labels == {0: "b", 1: "a", 2: "z"}


@pytest.mark.parametrize("invalid", ["", "   ", False, 1.5, None, -2, 2**63])
def test_invalid_labeled_batch_registers_nothing(invalid):
    net = TransitionNetwork(["old"])
    with pytest.raises(ArgumentError):
        net.add_trajectories([["x", "y"], ["z", invalid]])
    assert net.labels == {0: "old"}
    net.extend_trajectory(["new"])
    assert net.labels == {0: "old", 1: "new"}
    assert net.edge_weights == {(0, 1): 1}


def test_label_assignment_follows_overflow_preflight():
    net = TransitionNetwork(["a"])
    net.add_visit("a", 2**64 - 1)
    with pytest.raises(OverflowError):
        net.extend_trajectory(["b"])
    with pytest.raises(OverflowError):
        net.add_trajectories([["c"], ["d", "e"]])
    assert net.n_frames == net.n_trajectories == net.n_nodes == 1
    assert net.labels == {0: "a"}
    net.extend_trajectory([-1, "f"])
    assert net.labels == {0: "a", 1: "f"}
    assert net.n_transitions == 0


def test_label_round_trip_rename_and_release():
    net = TransitionNetwork([42, 7, 42])
    net.build_incoming_index()
    assert net.labels == {}
    assert net.get_label(7) is None
    net.set_label(42, "α")
    net.set_label(42, "α")
    net.set_label(7, "Α")
    assert net.get_id("α") == 42
    assert net.get_label(7) == "Α"
    net.set_label("α", "Basin A")
    assert net.get_label(42) == "Basin A"
    with pytest.raises(KeyError):
        net.get_id("α")
    net.labels.clear()
    assert net.labels == {42: "Basin A", 7: "Α"}
    net.remove_label("Basin A")
    net.remove_label(42)
    assert net.get_label(42) is None
    net.set_label(7, "Basin A")
    assert net.get_id("Basin A") == 7
    net.clear_labels()
    net.clear_labels()
    assert net.labels == {}
    with pytest.raises(KeyError):
        net.get_id("Basin A")
    assert net.has_incoming_index
    assert net.edge_weights == {(42, 7): 1, (7, 42): 1}
    net.extend_trajectory([7])
    assert net.edge_weight(42, 7) == 2


def test_conflict_preserves_both_labels_and_counts():
    net = TransitionNetwork([5, 99])
    net.set_label(5, "first")
    net.set_label(99, "last")
    with pytest.raises(ValueError, match="already belongs"):
        net.set_label("last", "first")
    assert net.labels == {5: "first", 99: "last"}
    assert net.get_id("first") == 5
    assert net.get_id("last") == 99
    assert net.edge_weight("first", "last") == 1
    with pytest.raises(KeyError):
        net.set_label(100, "new")
    assert net.n_nodes == 2


@pytest.mark.parametrize("bad", ["", " \t", 10, None, False, b"state"])
def test_label_validation(bad):
    net = TransitionNetwork([1])
    with pytest.raises(ArgumentError):
        net.set_label(1, bad)
    assert not net.labels


def test_unknown_numeric_string_never_creates_a_node_or_coerces_to_id():
    net = TransitionNetwork()
    for call in (
        lambda: net.add_visit("1"),
        lambda: net.add_transition("1", 2),
        lambda: net.add_transition(2, "1"),
    ):
        with pytest.raises(KeyError, match="1"):
            call()
    assert net.n_nodes == net.n_edges == 0
    net.add_transition(1, 2, 5)
    net.set_label(2, "1")
    assert net.node_weight("1") == 0
    assert net.node_weight(1) == 5
    assert net.edge_weight(1, "1") == 5
    assert net.nodes_by_weight(["1", 1]) == [1, 2]


def test_mixed_references_cover_counts_adjacency_and_rankings():
    net = TransitionNetwork([10, 20, 30, 10])
    net.set_label(10, "A")
    net.set_label(20, "B")
    net.add_transition("A", "B", 3)
    net.add_transition(10, "A", 2)
    net.add_transition("A", 50)
    net.add_visit("B", 8)
    assert net.node_weight("A") == 7
    assert net.node_weight("B") == 9
    assert net.edge_weight("A", 20) == 4
    assert net.edge_weight(20, "A") == 0
    assert net.out_edges("A") == {20: 4, 10: 2, 50: 1}
    assert net.in_edges("A") == {10: 2, 30: 1}
    assert net.heaviest_out_edge("A") == (20, 4)
    assert net.out_neighbors_by_weight("A", include_self=False) == [20, 50]
    assert net.heaviest_node(["A", 30, "B"]) == 20
    assert net.nodes_by_weight(np.array(["A", "B"])) == [20, 10]
    assert net.nodes_by_weight(np.array([30, "A"], dtype=object)) == [10, 30]


def test_edits_keep_only_surviving_labels_and_copies_are_independent():
    net = TransitionNetwork([3, 1, 2, 3, 5, 2, 1, 3])
    for i in net.original_ids:
        net.set_label(i, f"S{i}")
    edited = deepcopy(net)
    grouped = net.group_nodes([["S3", 1], [5, "S2"]], new_ids=["S1", 8], in_place=False)
    assert grouped.labels == {1: "S1"}
    assert grouped.get_label(8) is None
    assert grouped.edge_weight("S1", 8) == 2
    grouped.set_label("S1", "first")
    edited.group_nodes(["S3", 1], new_id="S1")
    assert edited.labels == {1: "S1", 2: "S2", 5: "S5"}
    assert edited.node_weight("S1") == 4
    edited.remove_nodes(["S5", 2])
    assert edited.labels == {1: "S1"}
    edited.add_visit(3)
    assert edited.get_label(3) is None
    for label in ("S2", "S3", "S5"):
        with pytest.raises(KeyError):
            edited.get_id(label)
    assert net.labels == {i: f"S{i}" for i in (1, 2, 3, 5)}
    assert net.node_weight("S1") == 2


def test_unknown_references_and_duplicate_members_are_atomic():
    net = TransitionNetwork([1, 2])
    net.set_label(2, "end")
    net.build_incoming_index()
    with pytest.raises(ValueError):
        net.group_nodes(["end", 2])
    for call in (
        lambda: net.group_nodes(["end", "missing"]),
        lambda: net.group_nodes([[1, "end"]], new_ids=["missing"], in_place=False),
        lambda: net.remove_nodes(["end", "missing"]),
        lambda: net.add_transition(3, "missing"),
        lambda: net.nodes_by_weight(["missing"]),
        lambda: net.node_weight("missing"),
    ):
        with pytest.raises(KeyError, match="missing"):
            call()
    assert net.labels == {2: "end"}
    assert net.node_weights == {1: 1, 2: 0}
    assert net.has_incoming_index
