"""Trajectory archives, text and NumPy inputs share one counting convention."""

import numpy as np
import pytest

from metabasis import TransitionNetwork as Network
from metabasis.io import (
    FormatError,
    TrajectoryBlock,
    iter_trajectory_blocks,
    save_trajectories,
    validate,
)

h5py = pytest.importorskip("h5py")


def archive(path, rows, **kwargs):
    save_trajectories(path, rows, compression="gzip", **kwargs)
    assert validate(path, "full")["valid"]
    return path


def compare(actual, expected):
    for attr in (
        "original_ids",
        "labels",
        "node_weights",
        "edge_weights",
        "n_frames",
        "n_trajectories",
        "dt",
    ):
        assert getattr(actual, attr) == getattr(expected, attr)


@pytest.mark.parametrize("size", [1, 2, 7, 262144])
def test_blocks_and_streamed_rewrite(tmp_path, size):
    long_label = "α\0β" * 5000
    rows = [["1", -1, "A", long_label, 42, "1"], [-1], [0, 42, "1", -1], [2**63 - 1]]
    path = archive(tmp_path / "data", iter(rows), dt="1 ps")
    expected = Network(rows, dt="1 ps")
    actual = Network.from_trajectory_file(path, block_size=size, track_microstates=True)
    compare(actual, expected)
    assert actual.node_for_microstate(long_label) == expected.get_id(long_label)
    offsets = [0] * len(rows)
    for block in iter_trajectory_blocks(path, block_size=size):
        i = block.trajectory_index
        assert block.position == offsets[i]
        assert len(block.states) <= size
        offsets[i] += len(block.states)
        assert block.end_of_trajectory == (offsets[i] == len(rows[i]))
    assert offsets == list(map(len, rows))
    path2 = archive(tmp_path / "copy", iter_trajectory_blocks(path, block_size=size))
    compare(Network.from_trajectory_file(path2), expected)
    with pytest.raises(FormatError):
        Network.load(path)
    with pytest.raises(ValueError):
        list(iter_trajectory_blocks(path, space="network"))


def test_generated_ids_in_different_files(tmp_path):
    a = archive(tmp_path / "a", ["a", "b"])
    b = archive(tmp_path / "b", ["b", "a"])
    c = archive(tmp_path / "c", [0, -1, 3])
    compare(
        Network.from_trajectory_file([a, b, c], block_size=1),
        Network([["a", "b"], ["b", "a"], [0, -1, 3]]),
    )
    net = Network([7, 5])
    net.set_label(7, "a")
    net.save(
        tmp_path / "d", trajectories=[7, "a"], relation="identity", compression="gzip"
    )
    joined = Network.from_trajectory_file([a, tmp_path / "d", b])
    assert joined.get_id("a") == 7 and joined.get_id("b") == 0
    assert joined.edge_weights == {(7, 0): 1, (7, 7): 1, (0, 7): 1}
    net.set_label(7, "b")
    net.save(
        tmp_path / "e", trajectories=[7, "b"], relation="identity", compression="gzip"
    )
    with pytest.raises(ValueError, match="Conflicting"):
        Network.from_trajectory_file([tmp_path / "d", tmp_path / "e"])


def test_dt_and_relations(tmp_path):
    a = archive(tmp_path / "a", [0, 1], dt="1 ps")
    b = archive(tmp_path / "b", [1, 1], dt="1000 fs")
    c = archive(tmp_path / "c", [0, 0], dt=1)
    assert Network.from_trajectory_file([a, b]).n_transitions == 2
    for files, dt in [([a, c], None), (a, 1), (c, "1 ps"), (a, "2 ps")]:
        with pytest.raises(ValueError, match="Incompatible"):
            Network.from_trajectory_file(files, dt=dt)
    net = Network([0, 1, 0], dt="2 ps")
    path = tmp_path / "graph"
    with pytest.raises(ValueError):
        net.save(
            path,
            trajectories=iter_trajectory_blocks(a),
            relation="identity",
            compression=None,
        )
    assert not path.exists()
    net.save(path, trajectories=iter_trajectory_blocks(a), compression=None)
    assert validate(path, "full")["valid"]
    compare(Network.from_trajectory_file(path), Network([0, 1], dt="1 ps"))
    with pytest.raises(ValueError):
        list(iter_trajectory_blocks(path, space="network"))
    net.save(
        path,
        trajectories=[1, -1, 0],
        relation="identity",
        overwrite=True,
        compression="gzip",
    )
    assert next(iter_trajectory_blocks(path, space="network")).states.tolist() == [
        1,
        -1,
        0,
    ]
    with pytest.warns(UserWarning, match="trajectories"):
        net.save(path, overwrite=True, compression="gzip")
    with pytest.raises(FormatError):
        Network.from_trajectory_file(path)


@pytest.mark.parametrize("ext,sep", [("csv", ","), ("tsv", "\t")])
def test_delimited_input(tmp_path, ext, sep):
    p = tmp_path / f"x.{ext}"
    p.write_text(
        f'id{sep}state\n1{sep}"0"\n2{sep}" α{sep}β "\n3{sep}-1\n4{sep}\n5{sep}1\n'
    )
    net = Network.from_trajectory_file(
        p, header=True, column="state", gap_token="", state_type="label", block_size=1
    )
    compare(net, Network(["0", f" α{sep}β ", "-1", -1, "1"]))
    compare(Network.from_trajectory_file(p, header=True), Network([1, 2, 3, 4, 5]))
    with pytest.raises(ValueError, match="record 5"):
        Network.from_trajectory_file(p, header=True, column=1, state_type="label")
    with pytest.raises(ValueError):
        Network.from_trajectory_file(p, header=True, column="missing")


def test_text_files_and_explicit_ids(tmp_path):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("a\nb\n-1\n")
    b.write_text("b\na\n")
    n = tmp_path / "c.npy"
    np.save(n, np.array([0, 3], dtype=np.uint64))
    compare(
        Network.from_trajectory_file([a, b, n], block_size=2, state_type="label"),
        Network([["a", "b", "-1"], ["b", "a"], [0, 3]]),
    )
    a.write_text("1\n-1\n3\n4\n")
    compare(Network.from_trajectory_file(a, block_size=1), Network([1, -1, 3, 4]))
    with pytest.raises(ValueError):
        Network.from_trajectory_file(a, gap_token="1")
    b.write_text("1\n-2\n")
    with pytest.raises(ValueError, match="b.txt, record 2"):
        Network.from_trajectory_file(b)


@pytest.mark.parametrize("dtype", ["int32", "int64", ">i4", "uint32", "uint64"])
def test_numpy_matrix(tmp_path, dtype):
    rows = np.array([[9, 10, 10], [10, 0, 9]], dtype=dtype)
    p = tmp_path / "a.npy"
    np.save(p, rows)
    for path in [p, archive(tmp_path / "a", rows)]:
        compare(
            Network.from_trajectory_file(path, block_size=1), Network(rows.tolist())
        )


@pytest.mark.parametrize(
    "rows",
    [
        np.array([2**63], np.uint64),
        np.array([1.2]),
        np.array([[[]]]),
        np.array([None]),
        np.array([-2]),
        np.empty((0, 2), np.int32),
    ],
)
def test_invalid_numpy_inputs(tmp_path, rows):
    p = tmp_path / "a.npy"
    np.save(p, rows)
    with pytest.raises((ValueError, TypeError, OverflowError)):
        Network.from_trajectory_file(p)
    with pytest.raises((ValueError, TypeError, OverflowError)):
        save_trajectories(tmp_path / "bad", rows, compression=None)
    assert not (tmp_path / "bad").exists()


def test_short_runs_cross_offset_buffer(tmp_path):
    rows = np.arange(65540, dtype=np.int32).reshape(-1, 1) % 100
    path = archive(tmp_path / "a", rows)
    compare(Network.from_trajectory_file(path), Network(rows))
    with h5py.File(path, "r+") as f:
        f["trajectories/offsets"][65536] = 65535
    with pytest.raises(FormatError):
        Network.from_trajectory_file(path)


def test_scoped_validation_and_bad_blocks(tmp_path):
    path = tmp_path / "a"
    Network([0, 1]).save(path, trajectories=["a", "b"], compression=None)
    with h5py.File(path, "r+") as f:
        f["trajectories/states"][0] = -2
    assert validate(path, "full", "network")["valid"]
    compare(Network.load(path), Network([0, 1]))
    with pytest.raises(FormatError):
        validate(path, "full")
    with pytest.raises(FormatError):
        Network.from_trajectory_file(path)
    for blocks in [
        [TrajectoryBlock(0, 0, np.array([1]), False)],
        [TrajectoryBlock(0, 1, np.array([1]), True)],
    ]:
        with pytest.raises(ValueError):
            save_trajectories(tmp_path / "b", blocks, compression=None)


def test_streamed_generated_labels_bind_to_linked_catalogue(tmp_path):
    local = archive(tmp_path / "a", ["a", "b", "a"])
    net = Network(["b", "a", "b"], track_microstates=True)
    net.remove_nodes(["a"])
    linked = tmp_path / "b"
    net.save(
        linked,
        trajectories=iter_trajectory_blocks(local, block_size=1),
        relation="mapped",
        compression=None,
    )
    assert validate(linked, "full")["valid"]
    original = Network.from_trajectory_file(linked)
    assert original.get_id("a") == 1 and original.get_id("b") == 0
    assert next(iter_trajectory_blocks(linked, space="network")).states.tolist() == [
        -1,
        0,
        -1,
    ]


@pytest.mark.parametrize("relation", ["mapped", "identity"])
def test_linked_numeric_array_and_unknown_id(tmp_path, relation):
    net = Network([0, 1, 2], track_microstates=True)
    data = np.array([[0, 1, -1, 2], [2, 1, 1, 1]], dtype=">i4")
    path = tmp_path / "data"
    net.save(path, trajectories=data, relation=relation, compression=None)
    compare(Network.from_trajectory_file(path), Network(data))
    with pytest.raises(KeyError):
        net.save(
            tmp_path / "other",
            trajectories=np.array([0, 3]),
            relation=relation,
            compression=None,
        )
    assert not (tmp_path / "other").exists()


def test_invalid_block_metadata(tmp_path):
    a = TrajectoryBlock(0, 0, np.array([11]), False, dt="1 ps")
    b = TrajectoryBlock(0, 1, np.array([11]), True, dt="2 ps")
    c = TrajectoryBlock(0, 0, np.array([1]), True, generated={1})
    d = TrajectoryBlock(0, 0, np.array([3, 4]), True, labels={3: "a", 4: "a"})
    for blocks in [[a, b], [c], [d]]:
        with pytest.raises(ValueError):
            save_trajectories(tmp_path / "bad", blocks, compression="gzip")
