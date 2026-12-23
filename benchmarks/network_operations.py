"""Measure public API operations in a fresh process per case on Linux.

Run from the project root with python -m benchmarks.network_operations CASE.
See devguide/TRANSITION_NETWORK.md for the workloads and comparison data.
"""

import argparse
import gc
import resource
from pathlib import Path
from time import perf_counter

import numpy as np

from metabasis import TransitionNetwork

CASES = (
    "matrix",
    "reverse",
    "list",
    "int32",
    "grid",
    "shuffle",
    "sparse",
    "edits",
    "sweep",
)


def rss_mib():
    for line in Path("/proc/self/smaps_rollup").read_text().splitlines():
        if line.startswith("Rss:"):
            return int(line.split()[1]) / 1024
    raise RuntimeError("Linux RSS measurement unavailable")


def grid(n, case):
    segments = np.empty((n, 7), dtype=np.int64)
    ids = (
        np.random.default_rng(9521).permutation(n)
        if case == "shuffle"
        else np.arange(n)
    )
    segments[:, 0] = segments[:, 1] = segments[:, 3] = segments[:, 5] = ids
    segments[:, 2] = ids // 1000 * 1000 + (ids + 1) % 1000
    segments[:, 4] = (ids + 1000) % n
    segments[:, 6] = -1
    if case == "sparse":
        segments[:, :6] *= 1_000_000_007
    return segments.ravel()


def inputs(case):
    if case in ("grid", "shuffle", "sparse"):
        return grid(1_000_000, case)
    if case == "int32":
        values = np.arange(10_000_000, dtype=np.int32)
    else:
        values = np.arange(1_000_000, dtype=np.int64)
    values %= 4096
    values[333::97] = -1
    if case == "list":
        return values.tolist()
    if case == "int32":
        return values
    rows = values.reshape(-1, 10)
    return rows[:, ::-1] if case == "reverse" else rows


def construction(case):
    values = inputs(case)
    TransitionNetwork([0, 1])
    gc.collect()
    rss = rss_mib()
    start = perf_counter()
    net = TransitionNetwork(values)
    ms = (perf_counter() - start) * 1000
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 - rss
    print(f"{case} build_ms={ms:.2f} rss_mib={rss_mib() - rss:.2f} peak_mib={peak:.2f}")
    if case in ("grid", "shuffle", "sparse"):
        assert (net.n_nodes, net.n_edges, net.n_transitions) == (
            1_000_000,
            5_000_000,
            5_000_000,
        )
    else:
        frames = np.asarray(values)
        hops = np.count_nonzero((frames[..., :-1] != -1) & (frames[..., 1:] != -1))
        assert net.n_visits == net.n_transitions == hops
        assert net.n_trajectories == (len(frames) if frames.ndim == 2 else 1)


def edits(net):
    groups = [[i, i + 1] for i in range(0, 200, 2)]
    individual = net.copy()
    start = perf_counter()
    for group in groups:
        individual.group_nodes(group)
    repeated = perf_counter() - start
    start = perf_counter()
    independent = net.group_nodes(groups, in_place=False)
    copied = perf_counter() - start
    start = perf_counter()
    net.group_nodes(groups)
    batch = perf_counter() - start
    assert individual.node_weights == independent.node_weights == net.node_weights
    assert individual.edge_weights == independent.edge_weights == net.edge_weights
    print(
        f"edits repeated_ms={repeated * 1000:.2f} grouped_ms={copied * 1000:.2f} in_place_ms={batch * 1000:.2f}"
    )


def sweep(net):
    pairs = np.random.default_rng(531).integers(
        0, net.n_nodes, size=(50_000, 2), dtype=np.int64
    )
    net.add_trajectories(pairs)
    start = perf_counter()
    expected = []
    for node in net.original_ids:
        edge = net.heaviest_out_edge(node, include_self=False)
        expected.append(
            edge[0]
            if edge and edge[1] > 0 and net.node_weight(edge[0]) > net.node_weight(node)
            else node
        )
    individual = perf_counter() - start
    start = perf_counter()
    actual = net.ascent_candidates().tolist()
    batch = perf_counter() - start
    assert actual == expected
    print(f"sweep individual_ms={individual * 1000:.2f} batch_ms={batch * 1000:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    case = parser.parse_args().case
    if case in ("edits", "sweep"):
        operation = edits if case == "edits" else sweep
        operation(TransitionNetwork(grid(100_000, case)))
    else:
        construction(case)
