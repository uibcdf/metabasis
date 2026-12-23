"""Run the public snapshot, file ingestion and tracking benchmarks on Linux."""

import argparse
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import metabasis as mtb
from benchmarks.network_operations import grid
from metabasis import TransitionNetwork as Network

from . import graph as g
from . import trajectory as t
from .run import MIB, evict, measure


def fixture(case, small):
    """Load the prototype's exact synthetic counts outside timed sections."""
    arrays, queries = g.prepare(case, small)
    n = len(arrays[g.IDS])
    net = Network()
    graph = net._graph
    graph.import_nodes(arrays[g.IDS], arrays[g.WEIGHTS])
    if case == "sparse":
        graph.import_labels(
            [
                (int(k), "α\0" + v.decode())
                for k, v in zip(arrays[g.IDS], arrays[g.LABELS], strict=True)
            ],
            False,
        )
    src = np.repeat(
        np.arange(n, dtype=np.uint64), np.diff(arrays[g.OFFSETS]).astype(np.intp)
    )
    graph.import_edges(src, arrays[g.TARGETS].astype(np.uint64), arrays[g.COUNTS], 0)
    return net, arrays[g.IDS][queries].tolist()


def graph_case(path, case, net, keys, stats, checksum=False, rows=None):
    stats.update(nodes=net.n_nodes, edges=net.n_edges, checksum=checksum)
    measure(
        stats,
        "save",
        lambda: net.save(
            path, compression="zstd", checksum=checksum, trajectories=rows
        ),
    )
    stats["mib"] = path.stat().st_size / MIB
    key = keys[stats["run"] % len(keys)]
    evict(path)

    def outgoing():
        with Network.open(path) as view:
            return view.out_edges(key)

    assert measure(stats, "open_out", outgoing) == net.out_edges(key)
    with Network.open(path) as view:
        if case == "sparse":
            label = net.get_label(key)
            assert measure(
                stats, "label", lambda: view.node_weight(label)
            ) == net.node_weight(key)
        assert measure(
            stats, "weights", lambda: view.get_node_weights(keys)
        ).tolist() == [net.node_weight(k) for k in keys]
    evict(path)
    other = measure(stats, "load", lambda: Network.load(path))
    assert other.n_nodes == net.n_nodes and other.n_edges == net.n_edges
    assert other.n_visits == net.n_visits and other.n_transitions == net.n_transitions
    for k in keys:
        assert other.out_edges(k) == net.out_edges(k)
        assert other.node_weight(k) == net.node_weight(k)
        assert other.get_label(k) == net.get_label(k)
    del other
    if case == "grid" and not checksum:
        evict(path)
        other = measure(stats, "compact", lambda: Network.load(path, storage="compact"))
        assert other.storage == "compact" and other.n_transitions == net.n_transitions
        del other
    if not checksum and case != "combined":
        evict(path)
        assert measure(stats, "full", lambda: mtb.io.validate(path, "full"))["valid"]


def runs(case, small):
    data, expected = t.prepare(case, small)
    states = data[t.STATES]
    rows = (
        states.reshape(-1, 100)
        if case == "short"
        else np.split(states, data[t.OFFSETS][1:-1])
    )
    return rows, expected


def benchmark(small, rounds, work):
    for case in ("grid", "sparse", "hub"):
        if case == "hub":
            n = 66_001
            net = Network(np.column_stack([np.zeros(n, np.int64), np.arange(1, n + 1)]))
            keys = [0]
        else:
            net, keys = fixture(case, small)
        for label in ("grid", "checksum", "combined") if case == "grid" else [case]:
            rows = runs("stays", small)[0] if label == "combined" else None
            for run in range(1, rounds + 1):
                stats = dict(case=label, run=run)
                path = work / f"{label}-{run}.h5mtb"
                graph_case(path, label, net, keys, stats, label == "checksum", rows)
                yield stats
        del net
    for case in ("short", "stays"):
        rows, expected = runs(case, small)
        for run in range(1, rounds + 1):
            stats = dict(case=case, run=run)
            path = work / f"{case}-{run}.h5mtb"
            measure(
                stats,
                "save",
                lambda: mtb.io.save_trajectories(path, rows, compression="zstd"),
            )
            stats.update(
                mib=path.stat().st_size / MIB,
                nodes=expected.n_nodes,
                edges=expected.n_edges,
            )
            evict(path)
            net = measure(stats, "replay", lambda: Network.from_trajectory_file(path))
            assert (
                net.node_weights == expected.node_weights
                and net.edge_weights == expected.edge_weights
            )
            assert (
                net.n_frames == expected.n_frames
                and net.n_trajectories == expected.n_trajectories
            )
            yield stats
    n = 10_000 if small else 1_000_000
    values = grid(n, "grid")
    for run in range(1, rounds + 1):
        for tracking in (False, True):
            stats = dict(case="tracked" if tracking else "untracked", run=run)
            net = measure(
                stats, "build", lambda: Network(values, track_microstates=tracking)
            )
            stats.update(nodes=net.n_nodes, edges=net.n_edges)
            measure(stats, "group", lambda net=net: net.group_nodes([0, 1], new_id=0))
            assert net.n_nodes == n - 1
            if tracking:
                assert net.node_for_microstate(1) == 0
            del net
            yield stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, default=Path.cwd())
    args = parser.parse_args()
    if not __debug__ or args.rounds < 1:
        parser.error("Use at least one round and enable assertions")
    if args.cpu is not None:
        os.sched_setaffinity(0, [args.cpu])
    records = []
    with TemporaryDirectory(dir=args.workdir) as folder:
        for row in benchmark(args.small, args.rounds, Path(folder)):
            print(row["case"], row["run"], flush=True)
            records.append(row)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(dict.fromkeys(k for row in records for k in row))
        )
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
