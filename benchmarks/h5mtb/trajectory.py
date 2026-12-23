"""Read discrete HDF5 observations into the existing Rust transition counter."""

import numpy as np

from metabasis import TransitionNetwork

from .run import evict, measure, open_file

STATES = "trajectories/states"
OFFSETS = "trajectories/offsets"
BLOCK = 262144


def prepare(case, small):
    rng = np.random.default_rng(925)
    n = 100_000 if small else 10_000_000
    if case == "stays":
        offsets = np.linspace(0, n, 11, dtype=np.int64)
        offsets[1:-1] += rng.integers(-n // 40, n // 40, size=9)
        stay = 0.8
    else:
        offsets = np.arange(0, n + 1, 100, dtype=np.int64)
        stay = 0.2
    values = np.empty(n, np.int32)
    for start in range(0, n, BLOCK):
        end = min(n, start + BLOCK)
        shift = rng.choice(
            np.array([0, 1, -1, 64, -64], np.int32),
            size=end - start,
            p=[stay] + [(1 - stay) / 4] * 4,
        )
        values[start:end] = np.cumsum(shift) + (int(values[start - 1]) if start else 0)
    values %= 8192
    values[61::9973] = -1
    if case == "stays":
        rows = np.split(values, offsets[1:-1])
    else:
        rows = values.reshape(-1, 100)
    return {STATES: values, OFFSETS: offsets.astype(np.uint64)}, TransitionNetwork(rows)


def stream(path):
    with open_file(path) as file:
        data = file[STATES]
        offsets = file[OFFSETS][:].astype(np.int64)
        length = int(offsets[1])
        net = TransitionNetwork()
        if length <= BLOCK and np.all(np.diff(offsets) == length):
            # Amortize Python calls over complete short trajectories.
            step = (BLOCK // length) * length
            for start in range(0, len(data), step):
                net.add_trajectories(data[start : start + step].reshape(-1, length))
        else:
            for start, end in zip(offsets[:-1], offsets[1:], strict=True):
                net.add_trajectories(data[start : min(start + BLOCK, end)])
                for pos in range(start + BLOCK, end, BLOCK):
                    net.extend_trajectory(data[pos : min(pos + BLOCK, end)])
        return net


def benchmark(path, arrays, expected, stats):
    def load():
        with open_file(path) as file:
            return {k: file[k][:] for k in arrays}

    evict(path)
    result = measure(stats, "load", load)
    assert all(np.array_equal(result[k], v) for k, v in arrays.items())
    del result
    evict(path)
    net = measure(stats, "stream", lambda: stream(path))
    assert net.original_ids == expected.original_ids
    assert net.node_weights == expected.node_weights
    assert net.edge_weights == expected.edge_weights
    assert net.n_frames == expected.n_frames
    assert net.n_trajectories == expected.n_trajectories
    stats["positions"] = len(arrays[STATES])
    stats["trajectories"] = net.n_trajectories
    stats["edges"] = net.n_edges
