"""Measure batched queries, bounded traversal, grouping and source lookup."""

import argparse
import csv
import os
from pathlib import Path

import numpy as np

from metabasis import TransitionNetwork

from .h5mtb.run import measure
from .network_operations import grid


def benchmark(n, rounds):
    data = grid(n, "grid")
    net = TransitionNetwork(data, track_microstates=True)
    rng = np.random.default_rng(8931)
    src = rng.integers(n, size=100_000, dtype=np.int64)
    dst = (src // 1000) * 1000 + (src + 1) % 1000
    dst[::3] = src[::3]
    dst[1::3] = (src[1::3] + 37) % n
    node_ids = src.tolist()
    target_ids = dst.tolist()
    groups = [[i, i + 1] for i in range(0, 200, 2)]
    for run in range(1, rounds + 1):
        stats = dict(run=run, nodes=net.n_nodes, edges=net.n_edges, queries=len(src))
        left = measure(
            stats,
            "scalar_nodes",
            lambda: np.fromiter(
                map(net.node_weight, node_ids), dtype=np.uint64, count=len(src)
            ),
        )
        right = measure(stats, "batch_nodes", lambda: net.get_node_weights(src))
        assert np.array_equal(left, right)
        left = measure(
            stats,
            "scalar_edges",
            lambda: np.fromiter(
                map(net.edge_weight, node_ids, target_ids),
                dtype=np.uint64,
                count=len(src),
            ),
        )
        right = measure(stats, "batch_edges", lambda: net.get_edge_weights(src, dst))
        assert np.array_equal(left, right)
        probs = measure(
            stats,
            "batch_probabilities",
            lambda: net.get_transition_probabilities(src, dst),
        )
        assert np.array_equal(probs, right / net.get_node_weights(src))
        total = measure(
            stats,
            "blocks",
            lambda: sum(int(w.sum()) for _, _, w in net.iter_edge_blocks()),
        )
        assert total == net.n_transitions
        edited = net.copy()
        measure(stats, "group", lambda: edited.group_nodes(groups))
        assert edited.n_nodes == net.n_nodes - len(groups)
        measure(stats, "index", edited.build_microstate_index)
        assert edited.microstates_of_node(0).tolist() == [0, 1]

        def members():
            return sum(
                len(edited.microstates_of_node(i))
                for i in range(0, 200, 2)
                for _ in range(100)
            )

        assert measure(stats, "members", members) == 20_000
        edited.drop_microstate_index()
        assert not edited.has_microstate_index
        yield stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__ or args.rounds < 1:
        parser.error("Enable assertions and run at least one round")
    if args.cpu is not None:
        os.sched_setaffinity(0, [args.cpu])
    rows = list(benchmark(10_000 if args.small else 1_000_000, args.rounds))
    with args.output.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
