"""Print medians and logical throughput from the archived h5mtb CSVs."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

MIB = 1024**2


def summarize_view(path):
    groups = defaultdict(list)
    with path.open() as handle:
        for row in csv.DictReader(handle):
            groups[row["archived"], row["cache_mib"]].append(row)
    print(path.stem)
    for (archive, cache), rows in groups.items():
        print(
            f"trajectories={archive}  cache={cache} MiB  "
            f"file {int(rows[0]['file_bytes']) / MIB:.2f} MiB  "
            f"cold read {median(int(r['first_out_bytes']) for r in rows) / 1024:.0f} KiB  "
            f"warm {median(float(r['warm_us']) for r in rows):.1f} us"
        )


def summarize(path):
    groups = defaultdict(list)
    with path.open() as handle:
        for row in csv.DictReader(handle):
            groups[row["codec"], int(row["chunk"])].append(row)
    print(path.stem)
    for (codec, chunk), rows in sorted(groups.items()):

        def mid(key):
            return median(float(r[key]) for r in rows)

        # Use logical uncompressed bytes. Loading skips the query-only indexes.
        if "nodes" in rows[0]:
            n = mid("nodes")
            label_size = 13 if "label_cold_ms" in rows[0] else 0
            loaded = (24 + label_size) * n + 8 + 12 * mid("edges")
            written = loaded
            if label_size:
                written += (21 + 8) * n + 21 * ((n + 1023) // 1024)
            detail = (
                f"sweep {mid('sweep_ms'):.1f} ms  "
                f"cold weight/out {mid('weight_cold_ms'):.2f}/{mid('out_cold_ms'):.2f} ms  "
                f"warm out {mid('out_warm_us'):.1f} us"
            )
        else:
            written = loaded = 4 * mid("positions") + 8 * (mid("trajectories") + 1)
            detail = (
                f"stream {mid('stream_ms'):.1f} ms  "
                f"{mid('positions') / mid('stream_ms') / 1000:.1f} M positions/s  "
                f"+{mid('stream_rss_mib'):.2f} MiB RSS"
            )
        print(
            f"{codec:7} {chunk:6}  {mid('file_bytes') / MIB:5.2f} MiB  "
            f"write/read {written / MIB * 1000 / mid('write_ms'):5.0f}/"
            f"{loaded / MIB * 1000 / mid('load_ms'):5.0f} MiB/s  {detail}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path)
    args = parser.parse_args()
    for path in args.files or sorted(Path(__file__).with_name("results").glob("*.csv")):
        if path.stem == "view":
            summarize_view(path)
        else:
            summarize(path)
