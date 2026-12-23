"""Time temporary Rust builds of the storage variants without changing the library."""

import argparse
import csv
import os
import random
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "rust" / "src"
LAYOUTS = ("inline", "vector", "derived")
CASES = ("grid", "shuffled", "hubs", "small", "walk", "ring")


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise RuntimeError(f"Review benchmark adaptation for {before!r}")
    return text.replace(before, after)


def variant(layout, eager):
    """Keep production growth, adjacency lookup and pair counting in every build."""
    source = (SRC / "graph.rs").read_text()
    if eager:
        source = replace_once(
            source,
            "pub outgoing: Outgoing<I>,",
            "pub incoming: Vec<I>, pub outgoing: Outgoing<I>,",
        )
        source = replace_once(
            source,
            "outgoing.push(index);",
            "outgoing.push(index); self.nodes[edge.target.position()].incoming.push(index);",
        )
    if layout == "inline":
        return source
    source = replace_once(source, "pub id: i64,\n    pub weight: u64,", "pub id: i64,")
    if layout == "vector":
        source = replace_once(
            source,
            "pub nodes: Vec<Node<I>>,",
            "pub nodes: Vec<Node<I>>, pub weights: Vec<u64>,",
        )
        source = replace_once(
            source,
            "self.nodes.push(Node {",
            "self.weights.push(0); self.nodes.push(Node {",
        )
        return replace_once(source, "self.nodes[index].weight", "self.weights[index]")
    source = replace_once(
        source,
        "pub nodes: Vec<Node<I>>,",
        "pub nodes: Vec<Node<I>>, pub visits: HashMap<usize, u64>,",
    )
    source = replace_once(
        source, "self.nodes[index].weight", "*self.visits.entry(index).or_default()"
    )
    return replace_once(
        source, "self.record_visit(source, weight);", "self.n_visits += weight;"
    )


def configurations(experiment):
    if experiment == "storage":
        for name in ("standard", "compact", "large"):
            yield name, "inline", False
    elif experiment == "compact":
        # Same node weights and lazy incoming index in all three builds.
        for name in ("previous", "compact", "production"):
            yield name, "inline", False
    elif experiment == "capacity":
        for capacity in (2, 4, 6, 7, 8):
            yield str(capacity), "inline", False
    elif experiment == "lookup":
        for limit in (8, 24, 32):
            yield str(limit), "inline", False
    else:
        for layout in LAYOUTS:
            for eager in (False, True):
                yield layout, layout, eager


def compile_benchmarks(tmp, experiment):
    (tmp / "id_map.rs").write_text((SRC / "id_map.rs").read_text())
    (tmp / "storage.rs").write_text((SRC / "storage.rs").read_text())
    (tmp / "counting.rs").write_text((SRC / "counting.rs").read_text())
    (tmp / "mapping.rs").write_text((SRC / "mapping.rs").read_text())
    (tmp / "labels.rs").write_text((SRC / "labels.rs").read_text())
    (tmp / "main.rs").write_text((HERE / "kernels.rs").read_text())
    bins = {}
    for name, layout, eager in configurations(experiment):
        adjacency = (SRC / "adjacency.rs").read_text()
        if name == "previous":
            adjacency = "pub type Outgoing<I> = Vec<I>;"
        if experiment == "capacity":
            adjacency = replace_once(
                adjacency,
                "const INLINE_CAPACITY: usize = 7;",
                f"const INLINE_CAPACITY: usize = {name};",
            )
        (tmp / "adjacency.rs").write_text(adjacency)
        graph = variant(layout, eager)
        if experiment == "lookup":
            graph = replace_once(
                graph,
                "const LINEAR_LIMIT: usize = 8;",
                f"const LINEAR_LIMIT: usize = {name};",
            )
        (tmp / "graph.rs").write_text(graph)
        path = tmp / f"{name}-{int(eager)}"
        cmd = [
            "rustc",
            "--edition=2021",
            "-O",
            "-C",
            "target-cpu=native",
            "--cfg",
            layout,
            "main.rs",
            "-o",
            str(path),
        ]
        if eager:
            cmd.extend(["--cfg", "eager"])
        if name in ("previous", "large"):
            cmd.extend(["--cfg", "wide"])
        if experiment == "storage" and name == "compact":
            cmd.extend(["--cfg", "compact_counts"])
        if experiment == "compact" and name in ("previous", "compact"):
            cmd.extend(["--cfg", "framewise"])
        if experiment == "lookup":
            cmd.extend(["--cfg", "lookup"])
        subprocess.run(cmd, cwd=tmp, check=True)
        bins[name, eager] = path
    return bins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument(
        "--experiment",
        choices=("layout", "compact", "capacity", "lookup", "storage"),
        default="layout",
    )
    parser.add_argument(
        "--cases", choices=CASES + ("degree24", "degree32"), nargs="+", default=CASES
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rng = random.Random(2009)
    checks = {}
    with TemporaryDirectory() as tmp:
        bins = compile_benchmarks(Path(tmp), args.experiment)
        os.sched_setaffinity(0, {args.cpu})
        with args.output.open("x", newline="") as out:
            writer = None
            for case in args.cases:
                for r in range(args.rounds):
                    keys = list(bins)
                    rng.shuffle(keys)
                    for layout, eager in keys:
                        result = subprocess.check_output(
                            [bins[layout, eager], case], text=True
                        )
                        metrics = dict(item.split("=") for item in result.split())
                        signature = tuple(
                            metrics[k] for k in ("nodes", "edges", "hops", "checksum")
                        )
                        if signature != checks.setdefault(case, signature):
                            raise ValueError(
                                f"Result mismatch in {case}, {layout}, {eager}"
                            )
                        row = dict(
                            case=case,
                            trial=r + 1,
                            layout=layout,
                            eager=int(eager),
                            **metrics,
                        )
                        if writer is None:
                            writer = csv.DictWriter(
                                out, fieldnames=row.keys(), lineterminator="\n"
                            )
                            writer.writeheader()
                        writer.writerow(row)
                        out.flush()
                    print(case, r + 1, signature, flush=True)


if __name__ == "__main__":
    main()
