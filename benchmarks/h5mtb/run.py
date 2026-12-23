"""Linux disk benchmarks for the proposed h5mtb layout. See README.md."""

import argparse
import csv
import ctypes
import gc
import os
import random
import sys
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import h5py
import numpy as np

MIB = 1024**2
PAGE = os.sysconf("SC_PAGE_SIZE")
FILTERS = {
    "raw": {},
    "gzip": dict(compression="gzip", compression_opts=1, shuffle=True),
    "lzf": dict(compression="lzf", shuffle=True),
    "zstd": dict(compression=32015, compression_opts=(3,), shuffle=True),
    # Blosc2 HDF5 filter, level 1, byte shuffle, LZ4 (1) or Zstd (5).
    "b2lz4": dict(compression=32026, compression_opts=(0, 0, 0, 0, 1, 1, 1)),
    "b2zstd": dict(compression=32026, compression_opts=(0, 0, 0, 0, 1, 1, 5)),
    "zstd1": dict(compression=32015, compression_opts=(1,), shuffle=True),
}


def enable_filters(filters):
    if any(name.startswith(("b2", "zstd")) for name in filters):
        try:
            import hdf5plugin  # noqa: F401
        except ImportError:
            # PyTables registers Blosc2 with a shared HDF5 library in our environment.
            if any(name.startswith("b2") for name in filters):
                import tables

                tables.set_blosc2_max_threads(1)
    for name in filters:
        code = FILTERS[name].get("compression")
        if isinstance(code, int) and (
            not h5py.h5z.filter_avail(code) or h5py.h5z.get_filter_info(code) & 3 != 3
        ):
            raise RuntimeError(f"Missing HDF5 filter {code} for {name}. See README.md.")


def rss():
    return int(Path("/proc/self/statm").read_text().split()[1]) * PAGE


def read_bytes():
    for line in Path("/proc/self/io").read_text().splitlines():
        if line.startswith("read_bytes:"):
            return int(line.split()[1])
    raise RuntimeError("Linux process I/O accounting unavailable")


def measure(stats, phase, operation):
    """Measure elapsed time and additional sampled RSS above the input baseline."""
    gc.collect()
    trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
    if trim:
        trim(0)
    done = threading.Event()
    peak = baseline = rss()

    def sample():
        nonlocal peak
        while not done.wait(0.002):
            peak = max(peak, rss())

    thread = threading.Thread(target=sample)
    thread.start()
    before = read_bytes()
    start = perf_counter()
    try:
        result = operation()
        elapsed = perf_counter() - start
        stats[phase + "_read_bytes"] = read_bytes() - before
        stats[phase + "_ms"] = 1000 * elapsed
        stats[phase + "_rss_mib"] = (max(peak, rss()) - baseline) / MIB
        return result
    finally:
        done.set()
        thread.join()


def evict(path):
    # Only this benchmark's own synced file. Never clear system-wide caches.
    with path.open("rb") as file:
        os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def open_file(path, cache_mib=1):
    return h5py.File(path, "r", rdcc_nbytes=cache_mib * MIB, rdcc_nslots=1009)


def write_file(path, arrays, codec, chunk, *, append=False):
    with h5py.File(path, "a" if append else "w", libver="v110") as file:
        file.attrs["format"] = "h5mtb-benchmark"
        for name, data in arrays.items():
            # Tiny tables do not benefit from compression. Some third-party
            # filters also fail on inputs smaller than their own header.
            if not chunk or data.nbytes < 4096:
                file.create_dataset(name, data=data)
            else:
                file.create_dataset(
                    name, data=data, chunks=(min(len(data), chunk),), **FILTERS[codec]
                )
        file.flush()
    with path.open("rb") as file:
        os.fsync(file.fileno())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["grid", "sparse", "stays", "short"])
    parser.add_argument("--workdir", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--small", action="store_true")
    parser.add_argument(
        "--filters",
        nargs="+",
        choices=FILTERS,
        default=[f for f in FILTERS if f != "zstd1"],
    )
    parser.add_argument("--chunks", type=int, nargs="+")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to keep the correctness checks enabled")
    if args.cpu is not None:
        os.sched_setaffinity(0, [args.cpu])
    enable_filters(args.filters)
    if args.case in ("grid", "sparse"):
        from . import graph as suite

        chunks = args.chunks or [1024, 4096, 65536]
    else:
        from . import trajectory as suite

        chunks = args.chunks or [16384, 65536, 262144]
    if args.rounds < 1 or min(chunks) < 1024:
        parser.error("Use at least one round and 1,024 elements per chunk")
    cases = [
        (codec, chunk)
        for codec in args.filters
        for chunk in ([0] if codec == "raw" else chunks)
    ]
    print(
        sys.version.split()[0],
        "numpy",
        np.__version__,
        "h5py",
        h5py.__version__,
        "HDF5",
        h5py.version.hdf5_version,
        "workdir",
        args.workdir,
    )
    rng = random.Random(287)
    with (
        TemporaryDirectory(dir=args.workdir, prefix="h5mtb-") as tmp,
        args.output.open("x", newline="") as log,
    ):
        path = Path(tmp) / "test.h5mtb"
        arrays, expected = suite.prepare(args.case, args.small)
        sample = np.arange(16384, dtype=np.uint64)
        for codec in args.filters:
            write_file(path, {"probe": sample}, codec, 0 if codec == "raw" else 1024)
            with open_file(path) as file:
                np.testing.assert_array_equal(file["probe"][:], sample)
        writer = None
        for run in range(1, args.rounds + 1):
            rng.shuffle(cases)
            for codec, chunk in cases:
                stats = dict(case=args.case, run=run, codec=codec, chunk=chunk)
                measure(stats, "write", lambda: write_file(path, arrays, codec, chunk))
                stats["file_bytes"] = path.stat().st_size
                suite.benchmark(path, arrays, expected, stats)
                if stats["load_read_bytes"] == 0:
                    raise RuntimeError(
                        "No physical read observed. Choose disk storage for --workdir."
                    )
                if writer is None:
                    writer = csv.DictWriter(
                        log, fieldnames=list(stats), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(
                    {
                        k: round(v, 4) if isinstance(v, float) else v
                        for k, v in stats.items()
                    }
                )
                log.flush()
                print(
                    f"{args.case} {run} {codec} {chunk}: {stats['file_bytes'] / MIB:.2f} MiB, "
                    f"write {stats['write_ms']:.1f} ms, read {stats['load_ms']:.1f} ms",
                    flush=True,
                )


if __name__ == "__main__":
    main()
