# TransitionNetwork storage experiments

The archived CSVs below predate adaptive public ID lookup. Rerunning
the kernels uses the current ID index in every variant. The
[Python API benchmark](../network_operations.py) and its
[measurements](../../devguide/TRANSITION_NETWORK.md#python-api-measurements)
cover direct NumPy ingestion, adaptive indexing, batched grouping and ascent.

The [storage comparison](#storage-modes) measures all three public modes.
The [earlier graph results](COMPACT.md) cover internal index widths, short
outgoing lists, repeated states and the lookup threshold. The
[original experiment](RESULTS.md) and its [raw data](results.csv) compare
six combinations of node weights and incoming lists.
The timings describe the native core on one machine. They exclude Python
dispatch, trajectory validation and conversion to NumPy.

## Reproduce

Run from the repository root on Linux with Rust and Python available.
The supplied data used CPU 9. Choose an available logical CPU on another host.

```bash
conda activate MolI_dev@3.14
python benchmarks/layout/run.py --cpu 9 --experiment storage --rounds 3 --output /tmp/storage.csv
python benchmarks/layout/run.py --cpu 9 --rounds 5 --output /tmp/layout.csv
python benchmarks/layout/run.py --cpu 9 --experiment compact --rounds 3 --output /tmp/compact.csv
python benchmarks/layout/run.py --cpu 9 --experiment capacity --rounds 3 --output /tmp/capacity.csv
python benchmarks/layout/run.py --cpu 9 --experiment lookup --cases hubs degree24 degree32 --rounds 3 --output /tmp/lookup.csv
```

Use a fresh output path. For a smoke test, add `--cases small` and use one
round. The run script generates temporary builds from
[`graph.rs`](../../rust/src/graph.rs), [`adjacency.rs`](../../rust/src/adjacency.rs),
[`storage.rs`](../../rust/src/storage.rs)
and [`counting.rs`](../../rust/src/counting.rs).
It selects the integer types or varies the layout for the experiment and
compiles [the same kernels](kernels.rs) with `rustc -O -C target-cpu=native`.
The production extension stays untouched. The adaptations check their source
anchors and fail when the corresponding code needs review.

The reference machine was a Linux x86-64 host with an Intel Xeon E5-2630 v4
and 25 MiB of shared L3 per socket. Rust was 1.100.0. Each trial runs in a
fresh process pinned to one CPU. Variant order changes each round. Median
times reflect elapsed wall time on a shared host. The workload generator
uses fixed seeds. Rust hash tables keep their usual randomized state.

The original `results.csv` combines two sequential batches, `--cases grid shuffled`
and `--cases hubs small walk`. The second batch replaced trials affected by
overlapping jobs. The continuous walk and additional checks on incoming edge
IDs were added after measuring the two million-node cases. The timed graph
operations stayed the same.

The original data predates adoption of the inline layout with an optional
incoming index. The runner now adds eager lists to the temporary builds
that need them and times the production index builder for the lazy case.

## Storage modes

The [54 storage trials](storage.csv) compare the three native graph
specializations with the same counter. Each cell shows median graph RSS
growth in MiB and median build time in milliseconds across three runs.
RSS excludes the input and the optional incoming index. All modes reproduced
the node, edge and SSD candidate checksums from the earlier experiments.

| Workload | `standard` MiB / ms | `compact` MiB / ms | `large` MiB / ms |
| --- | ---: | ---: | ---: |
| Grid | 170.71 / 693.24 | 137.27 / 755.24 | 225.00 / 769.43 |
| Shuffled grid | 156.34 / 1368.78 | 137.27 / 1405.28 | 238.38 / 1419.37 |
| Walk | 39.09 / 443.95 | 34.55 / 409.10 | 55.97 / 422.64 |
| Ring | 110.56 / 310.97 | 102.93 / 315.13 | 156.34 / 329.08 |
| Hubs | 105.17 / 1024.26 | 96.98 / 985.92 | 184.68 / 1134.32 |
| Small | 2.80 / 10.88 | 2.49 / 10.53 | 3.93 / 11.09 |

`compact` used the least memory in each workload. Saving four bytes per
edge reduces the live payload by 19.07 MiB at five million edges. RSS also
includes allocator behavior and spare capacity. Construction speed depended
on the input. The default `standard` mode accommodates large edge totals
while keeping the same reference width as `compact`. Use `large` when
32-bit references cannot address the distinct records. See the
[storage rules](../../devguide/TRANSITION_NETWORK.md#storage-modes).

## Earlier experiments

The historical `--experiment compact` uses 64-bit weights throughout.
Its `layout` field identifies a reconstruction of
the previous design (`previous`, pointer-width references and `Vec` per node),
the new storage with the same frame-by-frame loop (`compact`), or the current
core with run counting (`production`). All three store weights inline and
build the reverse index on demand. In `capacity` the same field gives the
number of outgoing IDs that fit inside a node. In `lookup` it gives the
maximum degree for a linear scan. Both experiments keep run counting.

The default `layout` experiment uses the current core for the following variants.

| CSV field | Meaning |
| --- | --- |
| `inline` | A `u64` field in each node. Combined with `eager=1`, this is the library layout at the time of measurement. |
| `vector` | A growable `Vec<u64>` indexed by compact node index. |
| `derived` | Sum outgoing weights on access. A separate hash map stores independent visits and is bypassed when empty. |
| `eager=1` | Append an edge index to the destination's incoming list on every distinct edge insertion. |
| `eager=0` | Keep outgoing lists only. Time construction of a separate compressed reverse index after counting. |

The six weight variants use the same ID mapping, append-only edge records, outgoing
lists and degree threshold for edge lookup. Each run checks the number of
transitions, node weights against outgoing sums, incoming strengths where
available, and the total after explicit visits. Within each workload, the
runner compares checksums over IDs, counts, edges and selected destinations.

## Workloads

- **grid** uses a periodic 1,000 × 1,000 grid. Each site contributes a
  segment with 1–5 self-loops and 1–3 round trips to each of its right and
  lower neighbors. The five outgoing edges per node fit the linear lookup
  path. Each segment ends with a gap.
- **shuffled** permutes these same segments before ingestion. All physical
  state IDs, pairs and weights are unchanged. Discovery order, internal
  indices and memory locality change. Checksums include internal indices
  and therefore differ between the two cases.
- **hubs** uses 320 × 320 sites with additional excursions to 64 popular
  targets and uniformly sampled destinations. This exercises the hash
  index for sources with many neighbors.
- **small** uses the grid construction on 128 × 128 sites. The kernels
  repeat each small sweep 12 times and report the mean per sweep in each
  trial. The other cases use one sweep per trial.
- **walk** uses one continuous trajectory of 10,000,001 frames on a
  periodic 512 × 512 grid. Each step stays at the same site with probability
  191/256, moves to a nearest neighbor with probability 64/256 or jumps to
  a uniformly chosen site with probability 1/256. This case exercises many
  updates to existing counts and has asymmetric directed edges.
- **ring** uses one million segments of the form `[i, i, (i+1) % n, -1]`.
  Each node has exactly two outgoing edges.
- **degree24** and **degree32** use 65,536 sites on a ring. Each site makes
  a round trip to each of the next 12 or 16 sites, respectively. Three
  independently shuffled passes repeat those trips. Gaps separate trips.
  Both cases are available via `--cases`.

These synthetic workloads test layout and locality under controlled conditions.
They cannot predict the speed of a complete basin assignment or the
performance on any particular molecular data set.

## Reading the CSV

- `build_ms` times ingesting a pre-generated sequence into a new graph.
  `graph_kib` is the difference in process RSS from Linux
  `/proc/self/smaps_rollup` immediately before and after this operation.
  The input and query order are already resident. This estimate includes
  allocator effects and spare resident capacity. It excludes the optional
  reverse index and subsequent explicit visits. Peak RSS can be higher.
- `sum_ms` and `random_ms` read and sum one weight per node in compact
  index order and in a fixed random permutation. Local reads use internal
  indices directly. The public API also resolves original IDs.
- `ssd_ms` and `ssd_random_ms` perform the same two orders for one SSD
  candidate per node. Choose the heaviest non-self outgoing edge, break ties
  by lower original target ID, then follow it only when the target has higher
  node weight. The derived variant sums the source weight during the search
  and recomputes the target weight. The sweep excludes retries, path following,
  labeling and explicit visits. This rule is a common memory access pattern
  across the cases. It makes no claim about the correct definition
  of a basin on asymmetric data.
- `eager_ms` and `lazy_ms` sum all incoming edge weights grouped by target.
  `index_ms` constructs offsets and edge IDs with two edge passes and one
  prefix sum. `index_kib` is the exact array payload in KiB, with 64-bit
  offsets and 32-bit IDs in `standard` and `compact`. The original layout
  and `large` use 64-bit IDs on this host. `scan_ms` averages five independent one-target scans
  through the entire edge array. Missing measurements use zero.
- `lookup_ms` in the lookup experiment queries each distinct ordered pair
  once in shuffled order, reading its weight. The input consists of compact
  node indices. Preparing these pairs is outside the timer.
- `materialize_ms` constructs a temporary dense vector of node weights
  from outgoing lists. `sum_1_ms` and `sum_100_ms` repeat the sequential
  sum after adding three independent visits to 1% and 100% of nodes.
  `extra_*_kib` measures the further RSS increase and can understate the
  cost when the allocator reuses freed memory. `visits_*_capacity` records
  the capacity of the independent-visit map in entries.
