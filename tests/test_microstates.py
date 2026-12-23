"""Tracking must compose with existing graph edits without changing their counts."""

from copy import deepcopy

import numpy as np
import pytest

from metabasis import ArgumentError, TransitionNetwork


def test_tracking_is_opt_in():
    g = TransitionNetwork([1, 2, 3])
    assert not g.track_microstates
    with pytest.raises(ValueError, match="disabled"):
        g.project_states([1])
    with pytest.raises(ValueError, match="disabled"):
        g.node_for_microstate(1)
    with pytest.raises(ArgumentError):
        TransitionNetwork([1], track_microstates=1)


@pytest.mark.parametrize("mode", ["compact", "standard", "large"])
def test_original_labels_survive_edits_and_id_reuse(mode):
    rows = ["one", "two", -1, "two", "three", 8]
    g = TransitionNetwork(rows, storage=mode, track_microstates=True)
    g.add_visit(11)
    g.add_transition("three", 19)
    assert g.project_states(["one", 11, 19, -1]).tolist() == [0, 11, 19, -1]
    g.group_nodes([["one", "two"], [8, 11]], new_ids=[100, 8])
    g.group_nodes(["three", 100], new_id="three")
    assert g.project_states(rows).tolist() == [2, 2, -1, 2, 2, 8]
    copies = [deepcopy(g), g.to_storage("large"), g.copy()]
    g.remove_nodes(["three"])
    g.add_visit(2)
    g.set_label(2, "one")
    assert g.get_id("one") == 2
    assert g.node_for_microstate("one") == -1
    assert g.node_for_microstate(2) == -1
    assert g.project_states(rows).tolist() == [-1, -1, -1, -1, -1, 8]
    for copy in copies:
        assert copy.node_for_microstate("one") == 2
        assert copy.project_states(rows).tolist() == [2, 2, -1, 2, 2, 8]
    with pytest.raises(KeyError):
        g.node_for_microstate(100)
    with pytest.raises(KeyError):
        g.project_states(["unknown"])
    assert g.project_states([]).dtype == np.int64


def test_labels_freeze_only_on_successful_mutation():
    g = TransitionNetwork(["a", "b"], track_microstates=True)
    with pytest.raises(ValueError):
        g.set_label("a", "b")
    with pytest.raises(ValueError):
        g.group_nodes([[0, 1], [1]])
    g.group_nodes([])
    g.remove_nodes([])
    g.set_label(0, "a")
    g.add_visit(7)
    assert g.node_for_microstate(7) == 7
    g.set_label("a", "renamed")
    g.clear_labels()
    g.add_visit(10)
    assert g.node_for_microstate("a") == 0
    with pytest.raises(KeyError):
        g.node_for_microstate(10)
    with pytest.raises(KeyError):
        g.node_for_microstate("renamed")


def test_overflow_preserves_active_tracking_and_counts():
    g = TransitionNetwork(["a", "b"], storage="compact", track_microstates=True)
    g.add_transition(0, 0, 2**32 - 1)
    with pytest.raises(OverflowError):
        g.group_nodes(["a", "b"])
    g.add_transition(11, 12)
    assert g.project_states(["a", 1, 11, 12]).tolist() == [0, 1, 11, 12]


@pytest.mark.parametrize("mode", ["compact", "standard", "large"])
def test_projected_counts_match_successive_edits(mode):
    rng = np.random.default_rng(921)
    values = rng.integers(-1, 28, (7, 1031))
    g = TransitionNetwork(values, storage=mode, track_microstates=True)
    for i in range(5):
        a, b, c, d, removed = rng.choice(g.original_ids, 5, replace=False).tolist()
        before = g.project_states(values.ravel())
        copied = g.group_nodes([[a, b], [c, d]], new_ids=[211 + i, d], in_place=False)
        assert np.array_equal(g.project_states(values.ravel()), before)
        g.group_nodes([[a, b], [c, d]], new_ids=[211 + i, d])
        for obj in (g, copied):
            obj.remove_nodes([removed])
            projected = obj.project_states(values.ravel()).reshape(values.shape)
            expected = TransitionNetwork(projected, storage=mode)
            assert obj.original_ids == expected.original_ids
            assert obj.edge_weights == expected.edge_weights
            assert obj.node_weights == expected.node_weights
