"""Public h5mtb round trips, indexed access and corruption checks."""

import os

import numpy as np
import pytest

import metabasis as mtb
from metabasis import TransitionNetwork as Network
from metabasis.io import FormatError

h5py = pytest.importorskip("h5py")
MODES = ("compact", "standard", "large")


def saved(net, path, **kwargs):
    net.save(path, compression="gzip", **kwargs)


def same(left, right):
    for name in (
        "original_ids",
        "labels",
        "node_weights",
        "edge_weights",
        "n_frames",
        "n_trajectories",
        "n_visits",
        "n_transitions",
        "track_microstates",
        "dt",
    ):
        assert getattr(left, name) == getattr(right, name)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("target", MODES)
def test_native_roundtrip_and_view(tmp_path, mode, target):
    path = tmp_path / "graph.h5mtb"
    high = 2**63 - 1
    rows = [[high, "α\0b", 20, high, 20], [" name with spaces ", 3, -1, 3, high]]
    net = Network(rows, storage=mode, dt="0.2 ns", track_microstates=True)
    net.add_visit("α\0b", 2**32 + 3)
    net.add_transition(20, 3, 0)
    net.add_transition(3, 3)
    net.add_visit(8, 0)
    net.build_incoming_index()
    saved(net, path, include_incoming=True)
    assert mtb.io.validate(path, "full")["valid"]
    with Network.open(path, cache_ids=True) as view:
        assert view.dt == net.dt and view.storage == mode
        assert view.has_incoming_index and view.track_microstates
        assert view.n_nodes == net.n_nodes and view.n_edges == net.n_edges
        assert view.n_frames == net.n_frames and view.n_trajectories == 2
        assert view.n_visits == net.n_visits and view.n_transitions == net.n_transitions
        assert dict(view.iter_nodes()) == net.node_weights
        assert {(s, t): w for s, t, w in view.iter_edges()} == net.edge_weights
        for node in net.original_ids:
            assert view.get_label(node) == net.get_label(node)
            assert view.node_weight(node) == net.node_weight(node)
            assert view.out_edges(node) == net.out_edges(node)
            assert view.in_edges(node) == net.in_edges(node)
            assert view.heaviest_out_edge(node) == net.heaviest_out_edge(node)
            assert view.out_neighbors_by_weight(
                node, include_self=False
            ) == net.out_neighbors_by_weight(node, include_self=False)
        assert view.get_id("α\0b") == net.get_id("α\0b")
        keys = [high, "α\0b", 8, high]
        assert view.get_node_weights(keys).tolist() == [
            net.node_weight(k) for k in keys
        ]
        assert view.edge_weight(3, 8) == 0
        assert (
            view.project_states(rows[0]).tolist()
            == net.project_states(rows[0]).tolist()
        )
        for key in ["zzz", "missing", 11]:
            with pytest.raises(KeyError):
                view.node_weight(key)
        it = view.iter_edges()
        next(it)
        restored = view.load(storage=target)
    for fn in [lambda: next(it), lambda: view.node_weight(3), view.load]:
        with pytest.raises(ValueError, match="closed"):
            fn()
    assert restored.storage == target and not restored.has_incoming_index
    same(net, restored)
    for g in (net, restored):
        g.extend_trajectory(["α\0b", 3])
    same(net, restored)
    assert restored.edge_weight(high, "α\0b") == 2


@pytest.mark.parametrize("state", ["empty", "deleted", "isolated", "gap", "zero"])
def test_empty_rows_and_no_continuation(tmp_path, state):
    path = tmp_path / "n"
    net = Network(track_microstates=True)
    if state == "deleted":
        net.add_trajectories([8, 9])
        net.remove_nodes([8, 9])
    elif state == "isolated":
        net.add_visit(17, 2**64 - 1)
    elif state == "gap":
        net.add_trajectories([9, 0, -1])
    elif state == "zero":
        net.add_trajectories([0])
    saved(net, path, include_incoming=True)
    assert mtb.io.validate(path, "full")["valid"]
    new = Network.load(path)
    same(net, new)
    if state != "isolated":
        new.extend_trajectory([3])
        net.extend_trajectory([3])
        same(net, new)
        if state == "zero":
            assert new.edge_weight(0, 3) == 1


def test_explicit_visits_unchanged_by_load_and_overflow(tmp_path):
    path = tmp_path / "n"
    net = Network()
    net.add_transition(7, 8, 2**64 - 1)
    saved(net, path)
    same(net, Network.load(path))
    with pytest.raises(OverflowError):
        Network.load(path, storage="compact")
    assert mtb.io.validate(path, level="full")["valid"]


def test_sparse_index_multiple_pages_and_large_row(tmp_path):
    path = tmp_path / "hub"
    n = 66_001
    values = (np.arange(n, dtype=np.int64) + 5) * 1111111
    rows = np.column_stack([np.full(n, 2, np.int64), values[::-1]])
    g = Network(rows, track_microstates=True)
    for i in range(2100):
        g.set_label(int(values[i]), f"state {i} 🌙")
    saved(g, path, checksum=True)
    assert mtb.io.validate(path, "full")["valid"]
    with Network.open(path, cache_mib=0) as v:
        assert v.get_id("state 2048 🌙") == values[2048]
        assert v.out_edges(2) == g.out_edges(2)
        assert v.node_weight(int(values[1050])) == 0
        assert v.heaviest_out_edge(2) == (int(values[0]), 1)
        assert v.get_node_weights([2, 2, "state 70 🌙"]).tolist() == [n, n, 0]
        with pytest.raises(ValueError, match="allow_scan"):
            v.in_edges(int(values[42]))
        assert v.in_edges(int(values[42]), allow_scan=True) == {2: 1}
    same(g, Network.load(path))


def test_archived_projection_is_independent_of_current_labels(tmp_path):
    path = tmp_path / "snapshot.h5mtb"
    rows = [["a", "b", "b"], ["c", "a", -1, "c"]]
    g = Network(rows, track_microstates=True)
    g.group_nodes(["a", "b"], new_id=14)
    g.remove_nodes(["c"])
    g.add_visit(2)
    g.set_label(2, "c")
    saved(g, path, trajectories=rows, relation="mapped")
    assert mtb.io.validate(path, "full")["valid"]
    with Network.open(path) as v:
        assert v.node_for_microstate("b") == 14
        assert v.node_for_microstate("c") == -1
        assert v.get_id("c") == 2
    h = Network.load(path)
    same(h, g)
    assert h.node_for_microstate("c") == -1
    original = Network.from_trajectory_file(path, block_size=1)
    same(original, Network(rows))
    blocks = list(mtb.io.iter_trajectory_blocks(path, space="network", block_size=2))
    assert np.concatenate([b.states for b in blocks]).tolist() == [
        14,
        14,
        14,
        -1,
        14,
        -1,
        -1,
    ]
    assert sum(b.end_of_trajectory for b in blocks) == 2
    h.extend_trajectory([14])
    assert h.edge_weights == g.edge_weights


def test_publication_failure_preserves_previous_file(tmp_path, monkeypatch):
    from metabasis.io import _snapshot

    path = tmp_path / "graph"
    net = Network([1, 2])
    saved(net, path)
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        saved(net, path)

    def interrupt(*args):
        raise RuntimeError("injected")

    with monkeypatch.context() as m:
        m.setattr(_snapshot, "write_network", interrupt)
        with pytest.raises(RuntimeError, match="injected"):
            saved(net, path, overwrite=True)
    with monkeypatch.context() as m:
        m.setattr(os, "replace", interrupt)
        with pytest.raises(RuntimeError, match="injected"):
            saved(net, path, overwrite=True)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
    other = tmp_path / "race"
    write = _snapshot.write_network

    def race(*args):
        write(*args)
        other.write_bytes(b"winner")

    monkeypatch.setattr(_snapshot, "write_network", race)
    with pytest.raises(FileExistsError):
        saved(net, other)
    assert other.read_bytes() == b"winner"


@pytest.mark.parametrize(
    "field,pos,value",
    [
        ("edges/offsets", 1, 5),
        ("edges/targets", 0, 90),
        ("edges/targets", 0, 2),
        ("nodes/ids", 0, 2),
        ("nodes/weights", 0, 1),
        ("edges/weights", 0, 6),
    ],
)
def test_malformed_graph_is_not_loaded(tmp_path, field, pos, value):
    path = tmp_path / "graph"
    saved(Network([0, 1, 0, 2]), path)
    with h5py.File(path, "r+") as f:
        f["network/" + field][pos] = value
    with pytest.raises(FormatError):
        mtb.io.validate(path, level="full")
    with pytest.raises(FormatError):
        Network.load(path)


def test_reverse_index_and_version_validation(tmp_path):
    path = tmp_path / "g"
    saved(Network([0, 1, 0, 2]), path, include_incoming=True)
    with h5py.File(path, "r+") as f:
        f["network/indexes/incoming/edge_positions"][0] = 0
    with pytest.raises(FormatError):
        mtb.io.validate(path, "full")
    with h5py.File(path, "r+") as f:
        f.attrs.modify("version_major", 2)
    with pytest.raises(FormatError):
        Network.open(path)


def test_cross_buffer_duplicates_and_batch_projection(tmp_path):
    path = tmp_path / "hub"
    keys = np.arange(65_540, dtype=np.int64) * 400003 + 100
    graph = Network(
        np.column_stack([np.zeros_like(keys), keys]), track_microstates=True
    )
    graph.group_nodes([int(keys[1]), int(keys[4])], new_id=8)
    graph.remove_nodes([int(keys[5])])
    saved(graph, path)
    with Network.open(path) as view:
        assert np.array_equal(
            view.project_states(keys[::-1]), graph.project_states(keys[::-1])
        )
        subset = np.array([keys[2], keys[7], 0, 8, keys[7]], dtype=np.int64)
        assert view.get_node_weights(subset).tolist() == [0, 0, 65539, 0, 0]
        with pytest.raises(KeyError):
            view.project_states([1, 2, 3, 4])
    with h5py.File(path, "r+") as f:
        targets = f["network/edges/targets"]
        targets[-1] = targets[0]
    with Network.open(path) as view:
        with pytest.raises(FormatError, match="Repeated target"):
            view.edge_weight(0, int(keys[0]))
        with pytest.raises(FormatError, match="Repeated target"):
            view.heaviest_out_edge(0)
    for operation in [
        lambda: mtb.io.validate(path, "full"),
        lambda: Network.load(path),
    ]:
        with pytest.raises(FormatError):
            operation()


def test_empty_blocks_and_zero_rows(tmp_path):
    from benchmarks.h5mtb.graph import sweep

    path = tmp_path / "g"
    g = Network(np.arange(65544, dtype=np.int32).reshape(-1, 1))
    g.add_transition(65537, 65539, 2)
    g.add_transition(65541, 65541, 5)
    saved(g, path)
    assert sweep(path) == 7
    assert mtb.io.validate(path, "full")["valid"]
    same(g, Network.load(path))
    saved(Network(), path, overwrite=True)
    assert sweep(path) == 0


def test_publication_validation_failure_and_snapshot_lock(tmp_path, monkeypatch):
    from metabasis.io import _validation

    g = Network([0, 1])
    path = tmp_path / "g"
    saved(g, path)
    data = path.read_bytes()

    def interrupt(*args):
        raise RuntimeError("verification failed")

    with monkeypatch.context() as patch:
        patch.setattr(_validation, "basic", interrupt)
        with pytest.raises(RuntimeError, match="verification failed"):
            saved(g, path, overwrite=True)

    def rows():
        yield [0, 1]
        g.add_transition(1, 0)

    with pytest.raises(RuntimeError):
        saved(g, path, overwrite=True, trajectories=rows())
    assert g.edge_weights == {(0, 1): 1}
    assert path.read_bytes() == data and list(tmp_path.iterdir()) == [path]


def test_filter_availability_and_small_tables(tmp_path, monkeypatch):
    from metabasis.io import _common

    available = _common.available_filter

    def without_zstd(code, write=False):
        return code != 32015 and available(code, write)

    monkeypatch.setattr(_common, "available_filter", without_zstd)
    path = tmp_path / "g"
    net = Network([0, 1])
    with pytest.raises(ValueError, match="unavailable"):
        net.save(path, compression="zstd")
    with pytest.warns(UserWarning, match="gzip"):
        net.save(path, trajectories=np.arange(5000), checksum=True)
    with h5py.File(path) as f:
        assert f["network/nodes/ids"].chunks is None
        assert f["trajectories/states"].compression == "gzip"
        assert f["trajectories/states"].fletcher32
    monkeypatch.setattr(_common, "available_filter", lambda code, write=False: False)
    same(Network.load(path), net)
    with pytest.raises(FormatError, match="filter"):
        mtb.io.validate(path)


@pytest.mark.parametrize(
    "failed",
    ["target", "source", "labels", "index", "utf8", "feature", "unit", "external"],
)
def test_invalid_schema_and_catalogue(tmp_path, failed):
    path = tmp_path / "g"
    net = Network(["a", "b", 50], track_microstates=True)
    net.group_nodes([0, 1], new_id=0)
    saved(net, path)
    with h5py.File(path, "r+") as f:
        src = f["mappings/state_to_node"]
        if failed == "target":
            src["node_ids"][1] = 400
        elif failed == "source":
            src["state_ids"][2] = 0
        elif failed == "labels":
            src["labels/bytes"][1] = ord("a")
        elif failed == "index":
            f["network/indexes/id/directory"][0] = 5
        elif failed == "utf8":
            src["labels/bytes"][1] = 255
        elif failed == "feature":
            f.attrs["required_features"] = "v2"
        elif failed == "unit":
            f["network"].attrs["dt_unit"] = "meter"
        else:
            del f["network/nodes/weights"]
            f["network/nodes/weights"] = h5py.ExternalLink("outside.h5", "/data")
    with pytest.raises(FormatError):
        mtb.io.validate(path, "full")
    if failed != "index":
        with pytest.raises(FormatError):
            Network.load(path)
