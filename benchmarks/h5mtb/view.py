"""Check whether an optional trajectory changes snapshot I/O and probe cache sizes."""

import argparse
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from . import graph, trajectory
from .run import enable_filters, evict, open_file, read_bytes, write_file


def check(path, arrays, queries, cache, archived, run):
    row = dict(
        run=run, archived=archived, cache_mib=cache, file_bytes=path.stat().st_size
    )
    evict(path)
    before = read_bytes()
    with open_file(path, cache) as file:
        snapshot = {k: file[k][:] for k in arrays}
    row["load_bytes"] = read_bytes() - before
    assert all(np.array_equal(v, snapshot[k]) for k, v in arrays.items())
    del snapshot
    expected = graph.query_results(arrays, queries, True)
    evict(path)
    before = read_bytes()
    with open_file(path, cache) as file:
        os.posix_fadvise(file.id.get_vfd_handle(), 0, 0, os.POSIX_FADV_RANDOM)
        view = graph.View(file)
        assert view.outgoing(queries[0]) == expected[0]
        row["first_out_bytes"] = read_bytes() - before
        assert [view.outgoing(k) for k in queries] == expected
        before = read_bytes()
        start = perf_counter()
        results = [view.outgoing(k) for k in queries]
        row["warm_us"] = round((perf_counter() - start) * 1e6 / len(queries), 4)
        row["warm_read_bytes"] = read_bytes() - before
        assert results == expected
    if not row["load_bytes"] or not row["first_out_bytes"]:
        raise RuntimeError("No physical reads observed")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to keep the correctness checks enabled")
    if args.cpu is not None:
        os.sched_setaffinity(0, [args.cpu])
    enable_filters(["zstd"])
    arrays, queries = graph.prepare("grid", False)
    rows, _ = trajectory.prepare("stays", False)
    with (
        TemporaryDirectory(dir=args.workdir, prefix="h5mtb-") as tmp,
        args.output.open("x", newline="") as log,
    ):
        path = Path(tmp) / "test.h5mtb"
        writer = None
        for run in range(1, 4):
            write_file(path, arrays, "zstd1", 4096)
            for archived in (False, True):
                if archived:
                    # The collection is independent of the current graph snapshot.
                    write_file(path, rows, "zstd", 65536, append=True)
                for cache in (1, 4):
                    row = check(path, arrays, queries, cache, archived, run)
                    if writer is None:
                        writer = csv.DictWriter(
                            log, fieldnames=list(row), lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(row)
            queries = queries[8:] + queries[:8]


if __name__ == "__main__":
    main()
