"""Compare construction paths on the same synthetic 1D walks.

Run with `python -m benchmarks.transition_network` in a development environment
with the benchmark extra. This measures counting plus graph assembly. The
NetworkX reference uses Python counters and assumes complete rows without gaps.
"""

from collections import Counter
from gc import collect
from itertools import pairwise
from statistics import median
from time import perf_counter

import networkx as nx
import numpy as np

from metabasis import TransitionNetwork


def networkx_counts(trajectories):
    nodes, edges = Counter(), Counter()
    for trajectory in trajectories:
        row = trajectory.tolist()
        nodes.update(row[:-1])
        nodes.setdefault(row[-1], 0)
        edges.update(pairwise(row))
    graph = nx.DiGraph(dt=1.0)
    graph.add_nodes_from((i, {"weight": w}) for i, w in nodes.items())
    graph.add_weighted_edges_from((i, j, w) for (i, j), w in edges.items())
    return graph


def incremental_counts(trajectories):
    net = TransitionNetwork(trajectories[0])
    for row in trajectories[1:]:
        net.add_trajectories(row)
    return net


def measure(builder, trajectories):
    timings = []
    for _ in range(7):
        collect()
        start = perf_counter()
        graph = builder(trajectories)
        timings.append(perf_counter() - start)
        del graph
    print(f"{builder.__name__} median {1000 * median(timings):.1f} ms")


def main():
    rng = np.random.default_rng(2026)
    steps = rng.integers(-2, 3, size=(100, 10_000))
    trajectories = (steps.cumsum(axis=1) + 100 * np.arange(100)[:, None]) % 10_000

    reference = networkx_counts(trajectories)
    for builder in (TransitionNetwork, incremental_counts):
        net = builder(trajectories)
        assert net.node_weights == nx.get_node_attributes(reference, "weight")
        assert net.edge_weights == nx.get_edge_attributes(reference, "weight")
    print(f"{trajectories.size} frames, {reference}, matching weights")
    del net, reference
    for builder in (TransitionNetwork, incremental_counts, networkx_counts):
        measure(builder, trajectories)


if __name__ == "__main__":
    main()
