# Storage choices for TransitionNetwork

The [follow-up measurements](COMPACT.md) cover the current compact graph
and the treatment of repeated states.

For a graph that grows during counting and then feeds local searches, keep a
**`u64` weight in each node and a list of outgoing edge IDs**. Build a compact
index by destination when an analysis needs incoming neighbors. The library
now implements this recommendation. “Current” in the historical comparison
below refers to the original layout with incoming lists on every node.

The [experiment](README.md) compares six layouts using the same counter.
Each cell below is the median of five fresh processes, pinned to one CPU.
Times are milliseconds. Memory is the increase in resident memory after
construction, in MiB. [Raw measurements](results.csv) include both traversal
orders, independent visits and all timings.

## One million nodes and five million directed edges

The grid took 10,998,921 transitions to build. The two weight columns time a
sum over all nodes in internal index order and in a random permutation.
The SSD column times one sweep in index order, choosing the largest outgoing
non-self edge and comparing the two node weights. A full SSD implementation
would do additional work.

| Node weight | Incoming lists | MiB | Build | Weight sum | Random sum | SSD step |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| In node (current) | Yes | 362.3 | 1,120.1 | 6.63 | 15.81 | 57.82 |
| Separate vector | Yes | 362.3 | 1,180.6 | 0.82 | 4.80 | 53.20 |
| Recomputed | Yes | 354.6 | 1,120.9 | 33.26 | 128.6 | 76.80 |
| **In node** | **No** | **263.1** | **937.5** | **3.94** | **12.77** | **45.58** |
| Separate vector | No | 263.1 | 974.0 | 0.84 | 5.04 | 46.30 |
| Recomputed | No | 255.4 | 951.0 | 24.78 | 131.9 | 72.00 |

Removing the per-node incoming lists while keeping the weight in the node
reduced memory by 27.4%, construction time by 16.3% and time for the SSD step
by 21.2%. On this 64-bit build, each node shrank from 64 to 40 bytes. The
remaining savings came from removing the storage backing each incoming list,
including unused capacity and allocator overhead. Both lists reference a
single edge record in the original implementation.

### Where the weight pays off

- **Inside the node.** The counter already accesses the source's outgoing
  list during each transition. Keeping the weight here uses one growable
  node buffer and had the lowest median build time on both million-node
  inputs.
- **In a separate vector.** The same memory footprint buys a contiguous
  buffer for weight-only passes. Without incoming lists, the vector was
  4.7 times as fast for the ordered grid sum and 2.5 times as fast for its
  random sum. The SSD step also touches adjacency lists and edge records.
  Its middle 50% of times overlapped for inline weights (44.74–46.95 ms)
  and vector weights (43.43–47.02 ms). Both layouts took 193.5 ms on the
  shuffled grid. The vector adds a second buffer to grow in sync with node
  indices. For frequent population scans, this trade can be worthwhile.
- **On access.** Omitting a counter saves 8 bytes per node, or 7.63 MiB per
  million nodes. A traversal can sum the source counts while choosing the
  best edge. It still has to read the target's outgoing list to compute its
  weight. Repeatedly selecting a high-degree target amplifies this cost.
  Constructing a temporary weight vector took 30.7 ms on the grid and
  100.4 ms on the shuffled grid, and restores the memory cost during use.

On the grid, the extra 36.5 ms to build with a separate vector would take
about 12 ordered weight-only passes to recover at the observed rates.
On the shuffled grid this estimate rises to 31. This calculation divides
the difference in median build times by the difference in median scan
times. Cache reuse in a real analysis can shift the crossover.

Only trajectory-derived weights can be fully reconstructed from edges.
`add_visit` contributes to a node without contributing to an edge. The
recomputed variant kept these increments in a sparse map. Adding visits
to 1% of grid nodes raised the subsequent sum from 24.78 to 35.30 ms.
At 100%, it took 158 ms and the map added about 26.5 MiB of resident
memory. A permanent counter supports both cases with a single update.
There is little reason to expose allocation and deallocation of weights.

## Sensitivity to graph structure and order

“Current” uses the weight field and both adjacency lists. “Inline”, “Vector”
and “Recomputed” below keep only outgoing lists. Inline and vector memory
use was nearly identical on the large inputs.

| Case | Nodes | Edges | Transitions | Current MiB | Inline MiB | Current build | Inline build | Vector build |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| grid | 1,000,000 | 5,000,000 | 10,998,921 | 362.3 | 263.1 | 1,120.1 | 937.5 | 974.0 |
| shuffled | 1,000,000 | 5,000,000 | 10,998,921 | 377.9 | 273.0 | 2,162.3 | 1,856.7 | 1,963.0 |
| walk | 260,018 | 1,189,427 | 10,000,000 | 88.86 | 64.44 | 902.0 | 775.2 | 834.7 |
| hubs | 102,400 | 2,147,066 | 4,401,688 | 214.2 | 183.9 | 1,225.3 | 1,159.4 | 1,133.7 |
| small | 16,384 | 81,920 | 179,931 | 6.06 | 4.43 | 15.81 | 13.21 | 12.78 |

The first four timing columns below use internal node order for the SSD
step. The final two use a random order on the same graph.

| Case | Current | Inline | Vector | Recomputed | Inline, random | Vector, random |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| grid | 57.82 | 45.58 | 46.30 | 72.00 | 254.7 | 252.5 |
| shuffled | 203.9 | 193.5 | 193.5 | 333.4 | 285.1 | 285.7 |
| walk | 32.31 | 30.32 | 29.83 | 49.07 | 49.97 | 50.39 |
| hubs | 57.07 | 57.77 | 56.13 | 2,306.3 | 62.28 | 60.71 |
| small | 0.678 | 0.674 | 0.673 | 0.917 | 1.23 | 1.23 |

- Shuffling entire input segments preserved all weighted pairs, while
  changing discovery order and memory placement. The inline sweep went
  from 45.58 to 193.5 ms. Visiting the original graph in random order
  took 254.7 ms. Both effects dwarf the difference between the two stored
  weight layouts. Keeping related data close together is worth testing in
  future read-only representations.
- In the hubs case, recomputing the selected target's weight on every
  query took about 40 times as long as keeping it in the node. A
  one-time precomputation could avoid these repeated scans. The separate
  materialization measurement for this workload was 29.61 ms, before
  the SSD step.
- On the continuous walk, removing incoming lists saved 24.4 MiB and
  reduced the median inline build time from 902 to 775 ms. The vector
  took 835 ms to build. It completed the SSD step about 0.5 ms sooner.
  On the smaller and hub workloads the vector had a lower median build
  time than the inline layout. Neither placement wins every workload.

## When to index incoming edges

This comparison holds the weight layout fixed at a separate vector. The
compact index contains one offset per node, a final sentinel and one
edge ID per edge. Its array payload is exactly `8 × (nodes + 1 + edges)`
bytes on this platform. The list cost is the measured increase in graph
RSS from enabling eager lists. The two memory columns therefore measure
different quantities. The compact sweep excludes index construction.

| Case | List cost (MiB) | Compact (MiB) | Build index | List sweep | Compact sweep | Scan for one target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| grid | 99.21 | 45.78 | 62.55 | 33.29 | 18.42 | 12.22 |
| shuffled | 104.9 | 45.78 | 306.9 | 91.04 | 57.01 | 12.32 |
| walk | 24.42 | 11.06 | 26.94 | 15.31 | 9.16 | 2.36 |
| hubs | 30.24 | 17.16 | 57.76 | 30.51 | 23.05 | 5.08 |
| small | 1.63 | 0.750 | 0.784 | 0.181 | 0.118 | 0.070 |

The first query has a cost. On the two million-node inputs, a single
unindexed query scanned all five million edges in about 12 ms. Building
the index took 63 or 307 ms. This is roughly the cost of 5 or 25 separate
scans. A batch of targets can share an edge pass, so these ratios should
not become a fixed threshold in the library.

For one full reverse sweep, the median sum of build, index and sweep
times per trial was 1,054 ms on the grid, versus 1,214 ms with eager
lists. On the shuffled grid the totals were close at 2,335 and 2,316 ms.
Subsequent sweeps can reuse the index. An algorithm that only needs total
incoming weights can accumulate them directly in one edge pass.

### Suggested behavior

1. Keep `out_edges` and each directed edge record available throughout
   construction. A missing reverse transition stays missing.
2. Preserve `in_edges`. For repeated queries or algorithms that need
   predecessors, build the compact index once in O(V + E) time, then
   enumerate a row in O(in-degree) time. Make the first-use cost explicit.
3. Store IDs so changes to an existing edge's weight are visible immediately.
   Drop the index when inserting a new edge or a new node. Allow releasing
   this optional memory after a reverse analysis.
4. Keep eager lists as an option to investigate for applications that
   continuously interleave topology growth and incoming queries. Rebuilding
   the compact index after each insertion would be costly. This experiment
   separated construction and analysis, so it cannot establish a crossover
   for that mixed workload.
