# h5mtb disk benchmarks

The [I/O guide](../../devguide/IO.md) explains the storage choices.
The public benchmark includes the production Rust and Python implementations.
The earlier prototype suite uses the format tag `h5mtb-benchmark` and
isolates the performance of the underlying arrays.

## Public API

Run the public benchmark from the repository root with the optimized
extension, h5py and the Zstandard filter available. Select a CPU on the
host and use a local disk for the working directory. The command writes
a CSV with one row per case per repetition.

```bash
OPENBLAS_NUM_THREADS=1 python -m benchmarks.h5mtb.end_to_end --cpu 9 --rounds 3 --output /tmp/public.csv
```

The initial [recorded measurements](public.csv) give the following medians on
ext4. Each save includes atomic publication and a structural check.
Loading includes reconstruction in Rust. Full validation is a separate
scan. Cold outgoing queries include opening the file, checking the schema
and returning the complete Python dictionary. Disk bytes use Linux
process accounting after a file-specific eviction request. The RSS
columns measure the sampled increase over each phase's input baseline.
Short-lived allocations can escape the 2 ms sampler.

| Case | MiB | Save ms | Load ms | Full validation ms | Open and query ms | Query KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grid | 6.81 | 392 | 635 | 1,511 | 8.30 | 192 |
| Grid with Fletcher32 | 6.82 | 387 | 615 | — | 8.67 | 192 |
| Grid plus ten million observations | 10.62 | 654 | 621 | — | 8.94 | 192 |
| Sparse IDs and UTF-8 labels | 5.90 | 4,419 | 636 | 3,931 | 14.40 | 208 |
| Single row of 66,001 edges | 0.02 | 26 | 31 | 124 | 15.96 | 24 |

- The grid and sparse cases reuse the prototype counts. The fixture uses
  native bulk imports outside timed phases. The grid has one million nodes
  and five million edges. Saving used 12.97 MiB of additional sampled RSS.
  Restoring the standard graph used 171.98 MiB. Loading directly into
  compact storage took 629 ms and used 138.66 MiB. Timing differences
  between the two checksum settings are small relative to run variation.
- The sparse case includes 250,000 indexed labels containing both a Greek
  character and a zero byte. The first label query through an open view
  took 5.94 ms. Building the on-disk indexes dominates the save time.
- Replaying the ten million observations in ten unequal runs took 280 ms
  with 8.98 MiB of additional sampled RSS. The 100,000 short runs took
  493 ms and 8.72 MiB. The benchmark verifies counts against direct
  construction and also times the independent archive writer.
- For tracking, a separate million-node input exercises the ordinary
  constructor and one in-place merge. Construction took 308 ms with
  tracking off and 306 ms with it on. Both measured 178.53 MiB of
  additional sampled RSS. The merge took 132 ms and 7.63 MiB with tracking
  off, or 156 ms and 30.89 MiB when freezing the source catalogue.

## Consolidation results

[Full rerun](consolidation.csv) uses the public command above with the
updated query implementation. To isolate the most affected operations,
the [paired comparison](paired.csv) alternated the initial compiled wheel
and the current optimized build on CPU 9. The table gives medians of three
rounds per build. Each round used a fresh process, one BLAS thread, a
temporary directory on the same ext4 volume and identical input seeds.

| Operation | Initial | Current |
| --- | ---: | ---: |
| Save 250,000 sparse IDs and indexed Unicode labels | 5,171 ms | 2,556 ms |
| Additional sampled RSS during that save | 62.76 MiB | 38.84 MiB |
| Open and return a row of 66,001 edges | 14.09 ms | 17.99 ms |
| Merge 100 pairs individually in place | 1,296 ms | 981 ms |
| Merge the same pairs in one independent copy | 25.04 ms | 21.75 ms |
| Merge the same pairs in one in-place batch | 13.00 ms | 10.12 ms |

Each process ran the `edits` case from `benchmarks.network_operations` on
100,000 grid nodes, timed the sparse fixture save with Zstandard and
measured the median of five open-and-read calls on the hub fixture with
file-specific eviction. The sparse and hub fixtures match
`benchmarks.h5mtb.end_to_end`. The paired results include the cost of
checking the entire requested row. The additional checks have a measurable
cost on high-degree nodes. The label writer stages sequential records and
sorts once per required ordering, emitting matching columns and directory
keys together. Timings vary with CPU and filesystem activity.

See [bulk in-memory query results](../../devguide/TRANSITION_NETWORK.md#measurements-for-large-selections)
for the one-million-node selection and reverse lookup measurements.

## Reproduce the prototype results

Use the project environment with the optimized Metabasis extension, NumPy
and h5py. The full comparison needs the Zstandard and Blosc2 HDF5 filters.
One option is `hdf5plugin`. The recorded environment had a system Zstandard
filter and PyTables registered Blosc2 against the same HDF5 library as
h5py. No extra codec is required for `--filters raw gzip lzf`.

From the repository root, select an available CPU and a directory on a
local filesystem with at least 200 MiB free. The working directory defaults
to the current directory. The runner cleans up its own temporary HDF5 files
and requires a new path for each CSV. Use `--small --rounds 1` for a quick
check. A RAM-backed working directory invalidates the disk measurements.

```bash
export OPENBLAS_NUM_THREADS=1 BLOSC_NTHREADS=1 BLOSC2_NTHREADS=1 OMP_NUM_THREADS=1
cpu=9
results=$(mktemp -d)
for case in grid sparse stays short
do
    python -m benchmarks.h5mtb.run "$case" --cpu "$cpu" --output "$results/$case.csv"
done
for case in grid sparse
do
    python -m benchmarks.h5mtb.run "$case" --cpu "$cpu" --filters zstd1 zstd \
        --output "$results/levels-$case.csv"
done
for case in stays short
do
    python -m benchmarks.h5mtb.run "$case" --cpu "$cpu" --filters zstd1 zstd \
        --chunks 65536 --output "$results/levels-$case.csv"
done
python -m benchmarks.h5mtb.view --cpu "$cpu" --output "$results/view.csv"
python -m benchmarks.h5mtb.summary "$results"/*.csv
```

Run `python -m benchmarks.h5mtb.summary` without arguments to summarize
the [archived measurements](results/). The runner uses three rounds and
shuffles the order within each round. The main comparison contains 192
runs, the Zstandard level comparison 48 runs and the archive/cache test
12 observations. Report each comparison separately to limit the impact of
changes in host load.

## What was measured

The host used an Intel Xeon E5-2630 v4 pinned to CPU 9, a WDC WDS500G1B0A
SSD with ext4, Python 3.14.10, NumPy 2.5.5, h5py 3.16.0, HDF5 2.2.0 and
PyTables 3.11.1. Results refer to these synthetic inputs and this machine.

| Case | Contents and checks |
| --- | --- |
| [grid](results/grid.csv) | 1,000,000 rows with four or six local targets each, five million edges, ID equal to row. Counts are geometric with heavier loops. |
| [sparse](results/sparse.csv) | 250,000 shuffled widely spaced IDs, 1,282,748 edges, a distinct 13-byte label per node and four hubs with 8,192 random destinations each. |
| [stays](results/stays.csv) | Ten unequal trajectories, 10 million positions, 80% probability of staying in the current state. |
| [short](results/short.csv) | 100,000 trajectories of 100 positions, 20% probability of staying in the current state. |

Both trajectory cases store signed 32-bit IDs, a gap every 9,973 positions
and unsigned 64-bit offsets. The reader batches complete short rows or
continues long rows through blocks of up to 262,144 observations. Every
streamed result must match the constructor on node order, visits, edge
counts, valid frames and trajectory count. The prototype reads the entire
offset vector. The frame buffer stays bounded as runs get longer.

The graph uses unsigned 32-bit targets, unsigned 64-bit counts and offsets,
and signed 64-bit IDs. The indexed case sorts each key column with a
parallel row vector and a directory of first keys every 1,024 entries.
This measures one possible lookup structure. The fixed-width synthetic
labels do not define the Unicode encoding for the format.

| CSV codec | HDF5 pipeline |
| --- | --- |
| `raw` | Contiguous uncompressed arrays |
| `gzip` | Byte shuffle and gzip level 1 |
| `lzf` | Byte shuffle and LZF |
| `zstd`, `zstd1` | Byte shuffle and Zstandard level 3 or 1 |
| `b2lz4`, `b2zstd` | Blosc2 with byte shuffle and LZ4 or Zstandard, level 1 |

Chunk lengths are in elements. Arrays smaller than 4 KiB stay contiguous.
An initial test with the installed Blosc2 filter failed on an 88-byte
offset vector. All configurations in the CSVs passed a filter probe and
data checks. The 4 KiB cutoff is a conservative choice for this prototype.

## Reading the CSVs

- `file_bytes` includes metadata and on-disk lookup indexes. `write_ms`
  includes file creation, closing and `fsync` from prepared arrays. `load_ms`
  includes opening, materializing arrays and closing. Loading skips the
  query-only index datasets. The timings omit graph-to-CSR conversion,
  reconstruction of the mutable Rust graph and validation of a production
  snapshot. Throughput uses logical array bytes per second.
- `sweep_ms` reads consecutive batches of 16,384 source rows, checks the
  target range and sums outgoing counts. `stream_ms` includes the Rust
  trajectory count. Each phase starts after a file-specific
  `POSIX_FADV_DONTNEED` request. Linux `/proc/self/io` supplies the
  `*_read_bytes` counters. Page eviction is advisory and drive caches
  remain active. Random probes request `POSIX_FADV_RANDOM` to limit read-ahead.
- `*_rss_mib` is the sampled increase in process RSS over the baseline
  with the input already allocated. Sampling every 2 ms can miss brief
  peaks. The Linux page cache is separate. The runner requests allocator
  trimming before sampling where available.
- `weight`, `out`, `label` and `hub` denote a weight by ID, a full outgoing
  dictionary by ID, a weight by label and a hub's outgoing dictionary.
  Each query is checked against the source arrays. The per-round cold
  median uses eight rows or all four hubs, reopening after eviction for
  each. `*_open_ms` covers opening the file and dataset handles.
  `*_cold_ms` covers the query including any key directory, target
  translation and Python result. `*_cold_bytes` covers opening and reading.
- `*_warm_us` is the per-query mean on a second pass over 128 keys or
  the four hubs with open handles. The HDF5 cache holds up to 1 MiB per
  dataset, so a warm filesystem can still require decompression.
  `hub_cached_ids_us` excludes preloading the 1.91 MiB public ID vector.
- The [view test](results/view.csv) compares the same grid before and after
  appending the independent `stays` collection. It measures a complete
  snapshot read, one cold outgoing row including opening, and a repeated
  128-row pass with a 1 or 4 MiB HDF5 cache per dataset. The warm pass
  registered zero storage reads in every run.

## Comparison on disk

Medians from the main comparison use 4,096 elements per graph chunk and
65,536 per trajectory chunk. The uncompressed baseline uses contiguous
storage. Graph times cover the array transfers described above.

| Codec | Grid MiB | Grid write ms | Grid read ms | Grid sweep ms | Stays MiB | Stays count ms | Short MiB | Short count ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw | 80.11 | 250 | 194 | 354 | 38.15 | 182 | 38.92 | 426 |
| Gzip | 7.60 | 635 | 268 | 253 | 4.28 | 290 | 8.19 | 565 |
| LZF | 10.02 | 312 | 277 | 261 | 5.67 | 290 | 10.20 | 534 |
| Zstandard 3 | 6.69 | 351 | 167 | 170 | 3.81 | 223 | 8.06 | 450 |
| Blosc2 LZ4 | 13.47 | 202 | 108 | 141 | 7.11 | 192 | 12.54 | 424 |
| Blosc2 Zstandard | 7.45 | 285 | 148 | 153 | 4.46 | 205 | 11.05 | 425 |

In a separate comparison, switching from Zstandard level 3 to level 1
reduced [grid](results/levels-grid.csv) write time from 397 to 336 ms
and [sparse](results/levels-sparse.csv) write time from 174 to 132 ms.
File sizes grew by less than 2% for both graphs. For trajectories the same
switch increased size from 3.81 to 4.37 MiB for [stays](results/levels-stays.csv)
and 8.06 to 11.01 MiB for [short](results/levels-short.csv). These results
support different levels for the two kinds of data.
