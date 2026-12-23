"""Array ingestion, indexing and overflow across native storage formats."""

from collections import Counter
from itertools import pairwise

import numpy as np
import pytest

from metabasis import ArgumentError, TransitionNetwork


@pytest.mark.parametrize("storage", ["compact", "standard", "large"])
@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.int64])
@pytest.mark.parametrize("width", [1, 7, 65_536, 65_537])
def test_chunks_do_not_join_rows_or_drop_pairs(storage, dtype, width):
    n = 2 if width >= 65_536 else 65_536 // width + 3
    row = np.arange(width, dtype=dtype) % 9
    if dtype == np.uint32:
        row += np.uint32(2**32 - 10)
    else:
        row[5::11] = -1
    # A zero row stride and negative column stride exercise non-contiguous input.
    states = np.broadcast_to(row[::-1], (n, width))
    net = TransitionNetwork(states, storage=storage)
    assert net.n_trajectories == n
    assert net.n_frames == n * np.count_nonzero(row != -1)
    pairs = Counter((i, j) for i, j in pairwise(row[::-1].tolist()) if -1 not in (i, j))
    assert net.edge_weights == {pair: weight * n for pair, weight in pairs.items()}
    assert net.n_transitions == n * pairs.total()
    net.extend_trajectory(np.array([11, 12], dtype=dtype))
    assert net.edge_weight(int(row[0]), 11) == 1
    assert net.n_trajectories == n


@pytest.mark.parametrize(
    "dtype", ["i1", "u1", "<i2", ">u2", ">i4", ">u4", "<u8", ">u8"]
)
def test_endianness_and_noncontiguous_columns(dtype):
    array = np.asfortranarray(np.array([[9, 3, 7, 8], [2, 9, 4, 2]], dtype=dtype))
    data = array[::-1, ::2]
    net = TransitionNetwork(data)
    assert net.original_ids == (2, 4, 9, 7)
    assert net.edge_weights == {(2, 4): 1, (9, 7): 1}


def test_shared_ragged_views_and_explicit_ids_reserved_across_types():
    base = np.arange(4100, dtype=np.uint32)
    rows = [base[i : i + 2] for i in range(4096)]
    net = TransitionNetwork(
        [["x", 3], *rows, base[11:8:-1], np.array([1, 4097], dtype=np.int32)]
    )
    assert net.get_id("x") == 4098
    assert net.n_trajectories == 4099
    assert net.n_transitions == 4100
    assert net.out_edges(11) == {12: 1, 10: 1}
    assert net.in_edges(3) == {4098: 1, 2: 1}
    net.extend_trajectory(np.array([2**32 - 1], dtype=np.uint32))
    assert net.edge_weight(4097, 2**32 - 1) == 1


def test_overflow_in_later_matrix_block_preserves_everything():
    net = TransitionNetwork(["a"], storage="compact")
    net.add_transition("a", 5, 2**32 - 2)
    net.build_incoming_index()
    rows = np.full((40_000, 2), 7, dtype=np.uint32)
    rows[-2:] = [0, 5]
    with pytest.raises(OverflowError):
        net.add_trajectories(rows)
    assert net.has_incoming_index and net.original_ids == (0, 5)
    assert net.n_trajectories == net.n_frames == 1
    net.extend_trajectory(np.array([5], dtype=np.int32))
    assert net.edge_weight("a", 5) == 2**32 - 1
    net.add_trajectories(np.array([[0], [5]], dtype=np.uint32))
    assert net.n_trajectories == 3
    assert net.n_transitions == 2**32 - 1


@pytest.mark.parametrize(
    "bad",
    [
        np.array([[1, 2], [3, -2]], dtype=np.int32),
        np.array([[2**63]], dtype=np.uint64),
        np.ma.array([[2, 3]], mask=[[False, True]]),
        np.empty((3, 0), dtype=np.uint32),
        [0, 1, False],
        [1, np.bool_(True)],
        [0, 2**63],
    ],
)
def test_invalid_inputs_do_not_mutate_existing_network(bad):
    net = TransitionNetwork([9, 10])
    net.build_incoming_index()
    with pytest.raises(ArgumentError):
        net.add_trajectories(bad)
    assert net.has_incoming_index
    net.extend_trajectory([11, np.int32(12)])
    assert net.edge_weights == {(9, 10): 1, (10, 11): 1, (11, 12): 1}
