"""The public query contract applies to memory and file-backed networks."""

from copy import deepcopy

import numpy as np
import pytest

from metabasis import ArgumentError
from metabasis import TransitionNetwork as Network
from metabasis.io import FormatError


@pytest.fixture(params=["memory", "view"])
def net(request, tmp_path):
    g = Network([99, "a", "b", 99, 99, "a", 2**63 - 1], track_microstates=True)
    g.add_transition(99, "b", 0)
    g.add_visit("a", 2**40)
    if request.param == "memory":
        yield g
    else:
        pytest.importorskip("h5py")
        path = tmp_path / "g"
        g.save(path, compression="gzip")
        with Network.open(path) as view:
            yield view


def test_batch_weights_and_ownership(net):
    result = net.get_node_weights(["a", 99, 0, "b", 2**63 - 1])
    assert result.dtype == np.uint64 and result.tolist() == [
        2**40 + 2,
        3,
        2**40 + 2,
        1,
        0,
    ]
    result[:] = 0
    assert net.get_node_weights().tolist() == [3, 2**40 + 2, 1, 0]
    src = np.array([0, 0, 99, 99, 1, 99, 99], np.int64)[::-1]
    dst = np.array([1, 2**63 - 1, 0, 1, 0, 99, 0], np.int64)[::-1]
    expected = [net.edge_weight(s, t) for s, t in zip(src, dst, strict=True)]
    values = net.get_edge_weights(src, dst)
    assert values.dtype == np.uint64 and values.tolist() == expected
    values[:] = 0
    assert net.get_edge_weights([99, "a", 99, "b"], ["a", "b", 0, 0]).tolist() == [
        2,
        1,
        2,
        0,
    ]
    assert net.get_edge_weights(src, src).tolist() == [
        net.edge_weight(i, i) for i in src
    ]
    assert net.get_node_weights([]).shape == net.get_edge_weights([], []).shape == (0,)
    for operation in (
        lambda: net.get_edge_weights(["a"], [0, 0]),
        lambda: net.get_node_weights([True]),
    ):
        with pytest.raises(ArgumentError):
            operation()
    for operation in (
        lambda: net.get_node_weights(["missing"]),
        lambda: net.get_edge_weights(["a"], [987]),
    ):
        with pytest.raises(KeyError):
            operation()


@pytest.mark.parametrize("key", [True, False, np.bool_(True), -1, 2**63, 1.0, " ", ""])
def test_identical_invalid_reference_handling(net, key):
    for operation in (
        net.node_weight,
        net.get_label,
        net.out_edges,
        net.in_edges,
        net.heaviest_out_edge,
        net.out_neighbors_by_weight,
        net.microstates_of_node,
        lambda k: net.edge_weight(0, k),
        lambda k: net.edge_weight(k, 1),
        net.source_id,
        net.get_id,
    ):
        with pytest.raises(ArgumentError):
            operation(key)
    for operation in (net.heaviest_out_edge, net.out_neighbors_by_weight):
        with pytest.raises(ArgumentError):
            operation(0, include_self=1)


def test_block_iteration(net):
    assert list(net.iter_nodes(block_size=2)) == [
        (99, 3),
        (0, 2**40 + 2),
        (1, 1),
        (2**63 - 1, 0),
    ]
    assert sorted(net.iter_edges(block_size=1)) == sorted(
        [(99, 0, 2), (0, 1, 1), (1, 99, 1), (99, 99, 1), (0, 2**63 - 1, 1), (99, 1, 0)]
    )
    for method in [net.iter_node_blocks, net.iter_edge_blocks]:
        for columns in method(block_size=2):
            assert 0 < len(columns[0]) <= 2
            assert all(
                len(c) == len(columns[0]) and c.dtype == np.int64 for c in columns[:-1]
            )
            assert columns[-1].dtype == np.uint64
            for arr in columns:
                arr[:] = 0
        with pytest.raises(ValueError):
            next(method(block_size=0))
    assert net.node_weight(99) == 3 and net.edge_weight(99, 0) == 2


def test_iterators_and_mutation():
    g = Network([1, 2, 3, 4])
    ids, weights = next(g.iter_node_blocks())
    for fn in (g.iter_nodes, g.iter_edges, g.iter_node_blocks, g.iter_edge_blocks):
        stream = fn(block_size=2)
        next(stream)
        g.add_transition(1, 2)
        with pytest.raises(RuntimeError, match="changed"):
            next(stream)
    g.remove_nodes([1, 3])
    assert ids.tolist() == [1, 2, 3, 4] and weights.tolist() == [1, 1, 1, 0]


@pytest.mark.parametrize("storage", ["compact", "standard", "large"])
def test_reverse_source_index(storage):
    n = Network([70, "a", 20, 3, 4, 70, "b"], storage=storage, track_microstates=True)
    assert n.microstates_of_node("a").tolist() == [0]
    n.build_microstate_index()
    assert not n.has_microstate_index
    n.group_nodes([[70, 20, "a"], [3, "b"]], new_ids=[200, "b"])
    assert not n.has_microstate_index
    with pytest.raises(KeyError):
        n.microstates_of_node(70)
    assert not n.has_microstate_index
    assert n.microstates_of_node(200).tolist() == [0, 20, 70]
    assert n.has_microstate_index
    assert n.microstates_of_node("b").tolist() == [1, 3]
    assert n.source_id("a") == 0
    n.add_visit(70)
    assert n.microstates_of_node(70).size == 0
    a = n.microstates_of_node("b")
    a[:] = 0
    copies = [deepcopy(n), n.to_storage("large")]
    m = n.group_nodes([200, 4], in_place=False)
    assert m.microstates_of_node(200).tolist() == [0, 4, 20, 70]
    assert n.microstates_of_node(200).tolist() == [0, 20, 70]
    n.remove_nodes(["b"])
    assert not n.has_microstate_index
    n.add_visit(1)
    assert n.microstates_of_node(1).size == 0
    assert n.node_for_microstate("b") == -1
    for other in copies:
        assert other.has_microstate_index
        assert other.microstates_of_node("b").tolist() == [1, 3]
        other.drop_microstate_index()
        other.drop_microstate_index()
        assert not other.has_microstate_index
        other.build_microstate_index()
        assert other.has_microstate_index


def test_disabled_and_empty():
    g = Network()
    assert not g.has_microstate_index
    assert g.get_node_weights().size == 0 and list(g.iter_edges()) == []
    for op in (g.build_microstate_index, lambda: g.microstates_of_node(20)):
        with pytest.raises(ValueError, match="disabled"):
            op()


def test_frozen_reverse_in_view(tmp_path):
    pytest.importorskip("h5py")
    path = tmp_path / "g"
    n = Network([42, 8, 2, 5], track_microstates=True)
    n.group_nodes([42, 8], new_id=12)
    n.remove_nodes([2])
    n.add_transition(2, 12)
    n.save(path, compression=None)
    with Network.open(path) as v:
        assert not v.has_microstate_index
        with pytest.raises(ValueError, match="allow_scan"):
            v.microstates_of_node(12)
        assert v.microstates_of_node(12, allow_scan=True).tolist() == [8, 42]
        assert not v.has_microstate_index
        v.build_microstate_index()
        assert v.has_microstate_index
        for k in n.original_ids:
            assert np.array_equal(n.microstates_of_node(k), v.microstates_of_node(k))
        assert v.microstates_of_node(2).size == 0
        v.drop_microstate_index()
        assert not v.has_microstate_index
        loaded = v.load()
        assert not loaded.has_microstate_index
    assert loaded.microstates_of_node(12).tolist() == [8, 42]
    with pytest.raises(ValueError, match="closed"):
        v.build_microstate_index()


@pytest.mark.parametrize("damage", ["duplicate", "target", "weight", "overflow"])
def test_queries_read_and_validate_the_whole_requested_row(tmp_path, damage):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "bad"
    Network([0, 1, 0, 2]).save(path, compression=None)
    with h5py.File(path, "r+") as f:
        e = f["network/edges"]
        if damage in ("duplicate", "target"):
            e["targets"][1] = 1 if damage == "duplicate" else 7
        else:
            e["weights"][1] = 4 if damage == "weight" else 2**64 - 1
    with Network.open(path) as v:
        assert v.edge_weight(1, 0) == 1
        for op in (
            lambda: v.out_edges(0),
            lambda: v.edge_weight(0, 1),
            lambda: v.get_edge_weights([0], [1]),
            lambda: v.heaviest_out_edge(0),
            lambda: v.out_neighbors_by_weight(0),
            lambda: list(v.iter_edges()),
        ):
            with pytest.raises(FormatError):
                op()


@pytest.mark.parametrize("mode", ["compact", "standard", "large"])
def test_high_degree_and_empty_rows(tmp_path, mode):
    pytest.importorskip("h5py")
    path = tmp_path / "row"
    n = 65538
    g = Network(
        np.column_stack((np.zeros(n, dtype=np.int64), np.arange(1, n + 1))),
        storage=mode,
    )
    g.add_transition(n, 0, 2)
    g.save(path, compression="gzip")
    with Network.open(path) as v:
        assert v.get_edge_weights([n, 2, 0, 0, 0, 1], [0, 0, n, 0, 1, 2]).tolist() == [
            2,
            0,
            1,
            0,
            1,
            0,
        ]
        assert sum(len(s) for s, _, _ in v.iter_edge_blocks(block_size=16384)) == n + 1
        assert v.get_node_weights([n, 0, n]).tolist() == [2, n, 2]


def test_checked_uint64_weight(tmp_path):
    pytest.importorskip("h5py")
    path = tmp_path / "big"
    g = Network()
    g.add_transition(0, 1, 2**64 - 2)
    g.add_transition(0, 0, 1)
    g.save(path, compression=None)
    with Network.open(path) as v:
        for obj in (g, v):
            assert obj.get_edge_weights([0, 0], [0, 1]).tolist() == [1, 2**64 - 2]
            assert obj.get_node_weights([0, 1]).tolist() == [2**64 - 1, 0]


def test_selected_probabilities(net):
    nodes = [99, "a", "a", "b", 2**63 - 1]
    expected = net.get_node_weights(nodes) / net.n_visits
    assert np.array_equal(net.get_node_probabilities(nodes), expected)
    values = net.get_transition_probabilities(
        [99, 99, 99, "a", "a", "a", "b", 2**63 - 1],
        ["a", "a", "b", "b", 99, 2**63 - 1, 99, 99],
    )
    assert values.dtype == np.float64
    assert np.array_equal(
        values, [2 / 3, 2 / 3, 0, 0.5, 0, 0.5, 1, np.nan], equal_nan=True
    )
    assert not len(net.get_transition_probabilities([], []))


def test_zero_mass_normalization(tmp_path):
    pytest.importorskip("h5py")
    g = Network()
    g.add_transition(5, 2, 0)
    g.save(tmp_path / "g", compression=None)
    with Network.open(tmp_path / "g") as v:
        for obj in (g, v):
            assert np.isnan(obj.get_node_probabilities()).all()
            assert np.isnan(obj.get_transition_probabilities([5, 2], [2, 5])).all()


def test_random_batches_and_repeated_edits(tmp_path):
    pytest.importorskip("h5py")
    rng = np.random.default_rng(98371)
    states = rng.integers(0, 1009, size=(20, 5500), dtype=np.int64) * 10**9
    g = Network(states, track_microstates=True)
    g.add_visit(0, 2**34)
    for i in range(3):
        ids = rng.choice(g.original_ids, 7, replace=False).tolist()
        groups = [ids[:2], ids[2:5]]
        new_ids = [i + 3, ids[2]]
        other = g.group_nodes(groups, new_ids=new_ids, in_place=False)
        g.group_nodes(groups, new_ids=new_ids)
        g.remove_nodes(ids[5:])
        other.remove_nodes(ids[5:])
        assert g.n_transitions == other.n_transitions
        assert g.edge_weights == other.edge_weights
        assert g.node_weights == other.node_weights
        for k in new_ids:
            assert np.array_equal(
                g.microstates_of_node(k), other.microstates_of_node(k)
            )
    src, dst = rng.choice(g.original_ids, (2, 4000))
    path = tmp_path / "random"
    g.save(path, compression="gzip")
    with Network.open(path, cache_mib=0) as v:
        assert np.array_equal(
            v.get_edge_weights(src, dst), g.get_edge_weights(src, dst)
        )
        p = g.get_transition_probabilities(src, dst)
        assert np.array_equal(
            p, v.get_transition_probabilities(src, dst), equal_nan=True
        )
        expected = g.transition_probabilities
        assert np.array_equal(
            p, [expected.get((s, t), 0) for s, t in zip(src, dst, strict=True)]
        )
        assert {(s, t): w for s, t, w in v.iter_edges()} == g.edge_weights


def test_consistency_of_accessed_ids_and_mapping(tmp_path):
    h5py = pytest.importorskip("h5py")
    p = tmp_path / "g"
    Network([0, 1, 0], track_microstates=True).save(p, compression=None)
    with h5py.File(p, "r+") as f:
        f["network/nodes/ids"][1] = 8
        f["mappings/state_to_node/node_ids"][0] = 1
    with Network.open(p) as v:
        for op in (
            lambda: v.node_weight(1),
            lambda: v.get_node_weights([1]),
            lambda: v.node_for_microstate(0),
            lambda: v.project_states([0]),
        ):
            with pytest.raises(FormatError):
                op()


def test_row_pair_key_widths():
    from metabasis.io._rows import pair_keys

    for n in (2**32, 2**32 + 1):
        src = [0, n - 1, 0, n - 1]
        dst = [0, 0, n - 1, n - 1]
        keys = pair_keys(src, dst, n)
        assert len(np.unique(keys)) == 4
        assert keys.argsort().tolist() == [0, 2, 1, 3]
