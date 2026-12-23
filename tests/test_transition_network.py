from collections import Counter
from itertools import pairwise

import numpy as np
import pytest
import pyunitwizard as puw

from metabasis import ArgumentError, TransitionNetwork


def test_empty_network_and_explicit_updates():
    net = TransitionNetwork(dt=0.25)
    assert net.dt == 0.25
    assert net.original_ids == ()
    assert net.n_nodes == net.n_edges == net.n_visits == net.n_transitions == 0
    assert net.node_weights == net.edge_weights == {}
    assert net.node_probabilities == net.transition_probabilities == {}

    net.add_transition(i=1, j=2, weight=3)
    assert net.node_weights == {1: 3, 2: 0}
    assert net.node_probabilities == {1: 1, 2: 0}
    assert net.edge_weights == {(1, 2): 3}
    net.add_visit(1)
    assert net.node_weight(1) == 4
    assert net.transition_probabilities == {(1, 2): 1.0}

    net.add_visit(np.int64(4), weight=np.uint64(2))
    net.add_transition(1, 2)
    net.add_transition(1, 4, 2)
    net.add_transition(4, 4, weight=3)
    assert net.node_weights == {1: 7, 2: 0, 4: 5}
    assert net.edge_weights == {(1, 2): 4, (1, 4): 2, (4, 4): 3}
    assert net.in_edges(4) == {1: 2, 4: 3}
    assert net.n_visits == sum(net.node_weights.values()) == 12
    assert net.n_transitions == sum(net.edge_weights.values()) == 9
    assert net.node_probabilities == {1: 7 / 12, 2: 0, 4: 5 / 12}
    assert net.transition_probabilities == {(1, 2): 2 / 3, (1, 4): 1 / 3, (4, 4): 1}
    assert net.n_frames == net.n_trajectories == 0


def test_overlapping_fragments_streaming_and_explicit_pairs_are_equivalent():
    row = [1, 2, 3, 3, 2, 3, 2, 1, 1]
    whole = TransitionNetwork(row)
    fragments = TransitionNetwork([row[:4], row[3:]])
    stream = TransitionNetwork(row[:4])
    stream.extend_trajectory(row[4:])
    pairs = TransitionNetwork()
    for i, j in pairwise(row):
        pairs.add_transition(i, j)

    for net in (whole, fragments, stream, pairs):
        assert net.node_weights == {1: 2, 2: 3, 3: 3}
        assert net.edge_weights == Counter(pairwise(row))
        assert net.n_visits == net.n_transitions == 8
        assert net.node_probabilities == {1: 2 / 8, 2: 3 / 8, 3: 3 / 8}
        for i in net.original_ids:
            assert net.node_weight(i) == sum(net.out_edges(i).values())
    assert whole.n_frames == stream.n_frames == 9
    assert fragments.n_frames == 10
    assert pairs.n_frames == 0


def test_manual_updates_preserve_trajectory_boundary():
    net = TransitionNetwork()
    net.add_transition(11, 10)
    net.extend_trajectory([20])
    assert net.n_trajectories == net.n_frames == 1
    assert net.node_weight(20) == 0
    net.add_visit(30, 5)
    net.add_transition(40, 50)
    net.extend_trajectory([60])
    assert net.edge_weights == {(11, 10): 1, (40, 50): 1, (20, 60): 1}
    assert net.node_weights == {11: 1, 10: 0, 20: 1, 30: 5, 40: 1, 50: 0, 60: 0}
    assert (net.n_frames, net.n_visits, net.n_transitions) == (2, 8, 3)


def test_zero_weight_creates_records_without_probability_mass():
    net = TransitionNetwork()
    net.add_transition(7, 9, weight=0)
    net.add_visit(10, weight=0)
    assert net.node_weights == {7: 0, 9: 0, 10: 0}
    assert net.edge_weights == {(7, 9): 0}
    assert net.node_probabilities == net.transition_probabilities == {}
    net.add_visit(7)
    assert net.node_probabilities == {7: 1, 9: 0, 10: 0}
    assert net.transition_probabilities == {}
    net.add_transition(7, 9)
    assert net.n_edges == 1
    assert net.transition_probabilities == {(7, 9): 1}


def test_directed_counts_and_self_loops():
    net = TransitionNetwork([0, 0, 1, 0, 1, 2, 2], dt=0.25)
    assert net.dt == 0.25
    assert net.n_trajectories == 1
    assert (net.n_frames, net.n_transitions) == (7, 6)
    assert (net.n_nodes, net.n_edges) == (3, 5)
    assert net.node_weights == {0: 3, 1: 2, 2: 1}
    assert net.edge_weights == {(0, 0): 1, (0, 1): 2, (1, 0): 1, (1, 2): 1, (2, 2): 1}
    assert net.out_edges(0) == {0: 1, 1: 2}
    assert net.in_edges(0) == {0: 1, 1: 1}
    assert net.edge_weight(2, 1) == 0
    assert net.node_probabilities == {0: 3 / 6, 1: 2 / 6, 2: 1 / 6}
    assert net.transition_probabilities == {
        (0, 0): 1 / 3,
        (0, 1): 2 / 3,
        (1, 0): 1 / 2,
        (1, 2): 1 / 2,
        (2, 2): 1,
    }


def test_ragged_trajectories_and_sparse_original_ids():
    large = 2**63 - 1
    net = TransitionNetwork([(large, 8, 8), np.array([3, 8], dtype=np.uint32), [3]])
    assert net.dt == 1
    assert net.original_ids == (large, 8, 3)
    assert net.n_trajectories == 3
    assert net.node_weights == {large: 1, 8: 1, 3: 1}
    assert net.edge_weights == {(large, 8): 1, (8, 8): 1, (3, 8): 1}
    assert net.in_edges(large) == {}
    assert net.node_weight(large) == 1
    with pytest.raises(KeyError):
        net.node_weight(0)
    with pytest.raises(KeyError):
        net.out_edges(9)


def test_gaps_split_segments_and_singletons_have_no_outgoing_probability():
    net = TransitionNetwork([[-1, 3, -1, 3, 5, -1, -1, 7], [5], [-1]])
    assert net.n_trajectories == 3
    assert net.n_frames == 5
    assert net.node_weights == {3: 1, 5: 0, 7: 0}
    assert net.out_edges(5) == {}
    assert net.in_edges(7) == {}
    assert net.edge_weights == {(3, 5): 1}
    assert net.transition_probabilities == {(3, 5): 1.0}
    singleton = TransitionNetwork([5])
    assert singleton.node_weights == {5: 0}
    assert singleton.node_probabilities == singleton.transition_probabilities == {}
    assert singleton.n_visits == singleton.n_transitions == 0


def test_independent_addition_and_continuation_at_chunk_boundaries():
    net = TransitionNetwork([10, 30])
    net.add_trajectories([30, 90])
    net.add_trajectories([[50], [10]])
    assert net.edge_weights == {(10, 30): 1, (30, 90): 1}
    net.extend_trajectory([30, 30, -1])
    net.extend_trajectory([100, 10])
    net.extend_trajectory([-1, 20])
    assert net.n_trajectories == 4
    assert net.original_ids == (10, 30, 90, 50, 100, 20)
    assert net.edge_weights == {(10, 30): 2, (30, 90): 1, (30, 30): 1, (100, 10): 1}
    assert net.out_edges(30) == {30: 1, 90: 1}
    assert net.in_edges(30) == {30: 1, 10: 2}
    assert net.transition_probabilities[30, 30] == 0.5
    assert net.node_weight(30) == 2


def test_repeated_state_across_native_chunks_continuations_and_gaps():
    state = 2**63 - 1
    length = 2 * 65_536 + 3
    net = TransitionNetwork([1, state])
    net.extend_trajectory(np.full(length, state, dtype=np.int64))
    net.extend_trajectory([state, -1, -1, state, state, 1])
    net.add_trajectories([[1, 1, 1], [1]])
    assert net.n_frames == length + 10
    assert net.n_visits == net.n_transitions == length + 6
    assert net.node_weights == {1: 3, state: length + 3}
    assert net.edge_weights == {
        (1, state): 1,
        (state, state): length + 2,
        (state, 1): 1,
        (1, 1): 2,
    }


def test_validation_before_mutation_preserves_previous_endpoint():
    net = TransitionNetwork([1])
    with pytest.raises(ArgumentError):
        net.add_trajectories([[2, 3], [4.5]])
    with pytest.raises(ArgumentError):
        net.extend_trajectory([[5, 6], [7]])
    net.extend_trajectory([8])
    assert net.n_trajectories == 1
    assert net.node_weights == {1: 1, 8: 0}
    assert net.edge_weights == {(1, 8): 1}


def test_counts_are_independent_of_inputs_and_exported_dictionaries():
    states = np.array([8, 7, 7])
    net = TransitionNetwork(states)
    states[:] = 1
    net.node_weights.clear()
    net.edge_weights[(8, 7)] = 17
    net.out_edges(8).clear()
    assert net.node_weights == {8: 1, 7: 1}
    assert net.edge_weight(8, 7) == 1
    assert net.out_edges(8) == {7: 1}


def test_numpy_batch_and_incremental_counts_match_reference():
    # Negative strides and more frames than a single native conversion buffer.
    rng = np.random.default_rng(2009)
    rows = rng.integers(-1, 15, size=(3, 70_000), dtype=np.int64)[:, ::-1]
    visits = Counter(dict.fromkeys(np.unique(rows[rows >= 0]), 0))
    hops = Counter()
    for row in rows.tolist():
        visits.update(i for i, j in pairwise(row) if -1 not in (i, j))
        hops.update((i, j) for i, j in pairwise(row) if -1 not in (i, j))
    streamed = TransitionNetwork(rows[0, :1])
    streamed.extend_trajectory(rows[0, 1:])
    streamed.add_trajectories(rows[1:])
    for net in (streamed, TransitionNetwork(rows)):
        assert net.node_weights == dict(visits)
        assert net.edge_weights == hops
        assert net.n_transitions == net.n_visits == hops.total() == visits.total()
        assert net.n_frames == np.count_nonzero(rows >= 0)
        assert net.n_edges == len(hops)
        for (i, j), weight in hops.items():
            assert (
                net.out_edges(i)[j]
                == net.in_edges(j)[i]
                == net.edge_weight(i, j)
                == weight
            )


def test_wide_degree_growth_and_nonconsecutive_states():
    states = np.zeros(20_001, dtype=np.int64)
    states[1::2] = 1_000_000_000 * np.arange(1, 10_001)
    net = TransitionNetwork(states[:1])
    for chunk in np.array_split(states[1:], 23):
        net.extend_trajectory(chunk)
    assert net.n_nodes == 10_001
    assert net.n_edges == 20_000
    assert net.node_weight(0) == 10_000
    assert net.in_edges(0) == net.out_edges(0) == dict.fromkeys(states[1::2], 1)


@pytest.mark.parametrize("bad", [-1, True, np.bool_(False), 1.5, None, 2**63])
def test_manual_state_id_validation(bad):
    net = TransitionNetwork()
    with pytest.raises(ArgumentError):
        net.add_visit(bad)
    with pytest.raises(ArgumentError):
        net.add_transition(bad, 2)
    with pytest.raises(ArgumentError):
        net.add_transition(2, bad)
    assert net.n_nodes == net.n_edges == 0


@pytest.mark.parametrize("bad", [-1, True, np.bool_(False), 1.0, "1", None, 2**64])
def test_manual_weight_validation(bad):
    net = TransitionNetwork()
    with pytest.raises(ArgumentError):
        net.add_visit(7, weight=bad)
    with pytest.raises(ArgumentError):
        net.add_transition(7, 9, weight=bad)
    assert net.n_nodes == net.n_edges == 0


def test_overflow_rejects_entire_update_before_mutation():
    limit = 2**64 - 1
    net = TransitionNetwork([8])
    net.add_transition(8, 8, weight=limit - 1)
    with pytest.raises(OverflowError):
        net.add_trajectories([[2, 3], [4, 5]])
    with pytest.raises(OverflowError):
        net.extend_trajectory([2, 3])
    net.extend_trajectory([-1, 2, 9])
    assert net.n_visits == net.n_transitions == limit
    assert net.n_frames == 3
    assert net.n_trajectories == 1
    with pytest.raises(OverflowError):
        net.add_transition(10, 11)
    with pytest.raises(OverflowError):
        net.add_visit(12)
    assert net.node_weights == {8: limit - 1, 2: 1, 9: 0}
    assert net.edge_weights == {(8, 8): limit - 1, (2, 9): 1}


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [[]],
        [-1, -1],
        [[1], []],
        np.empty((0, 2), dtype=int),
        np.array(1),
        np.ones((2, 2, 2), dtype=int),
        [0, -2],
        [1, True],
        np.array([False]),
        [1, 2.0],
        np.array([1.0]),
        [2**63],
        np.array([2**64 - 1], dtype=np.uint64),
        [1, [2]],
        "12",
        None,
        np.ma.array([1, 2], mask=[False, True]),
    ],
)
def test_invalid_trajectories(bad):
    with pytest.raises(ArgumentError) as exc:
        TransitionNetwork(bad)
    assert exc.value.code == "MTB-E001"


@pytest.mark.parametrize(
    "bad", [0, -0.1, True, None, np.inf, np.nan, "1 nm", "0 ps", [1]]
)
def test_invalid_dt(bad):
    with pytest.raises(ArgumentError, match="dt"):
        TransitionNetwork([0, 1], dt=bad)


def test_physical_interval_preserved():
    net = TransitionNetwork([2, 3], dt="0.5 ns")
    assert puw.get_value(net.dt, to_unit="ps") == pytest.approx(500)
    other = TransitionNetwork([3, 2], dt=net.dt)
    assert other.dt == net.dt
