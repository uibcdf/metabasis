# Compact storage and counting in TransitionNetwork

This experiment predates the public storage modes. Its final representation
corresponds to `storage="standard"`. See the [mode comparison](README.md#storage-modes)
for the results with 32-bit edge weights and 64-bit references.

Store each edge as two `u32` indices and a `u64` weight. Keep seven outgoing
edge IDs inside each node and grow a vector on the eighth. Index a source's
targets in the hash table when the ninth target appears. Count a run of
equal states with a boundary transition, when present, and one weighted
self-loop update for the remaining observations.

The [reproduction instructions](README.md) describe the workloads, compiler
and host. Each entry is the median of three fresh processes pinned to CPU 9.
All times are in milliseconds. Memory is the increase in resident memory
after building the native graph, with input resident and no incoming index.
Allocator reuse and spare capacity affect this metric. The tests use
synthetic inputs and exclude Python preprocessing. All 171 trials agreed on
counts, edge content and SSD candidate checksums within each workload.

## Separating storage from counting

The [compact trials](compact.csv) compare the previous representation,
compact storage with frame-by-frame counting and compact storage with run
counting. Both compact variants used the same resident memory to the
precision shown. The final two columns compare the previous and current
versions on a single SSD candidate sweep in node order.

| Workload | Previous MiB | Current MiB | Previous build | Compact build | Current build | Previous sweep | Current sweep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Grid | 263.05 | 170.71 | 989.71 | 866.48 | 718.52 | 39.15 | 44.21 |
| Shuffled grid | 273.01 | 156.34 | 2062.47 | 1525.78 | 1360.57 | 194.79 | 152.71 |
| Walk | 64.43 | 39.09 | 868.93 | 752.79 | 439.72 | 29.08 | 22.77 |
| Ring | 163.84 | 110.56 | 405.59 | 347.44 | 305.77 | 11.76 | 11.79 |
| Hubs | 183.94 | 105.17 | 1044.71 | 890.72 | 918.44 | 53.60 | 51.67 |
| Small | 4.43 | 2.80 | 11.83 | 10.13 | 8.70 | 0.54 | 0.58 |

The largest time saving came from the continuous walk. Many consecutive
frames share a state, so one lookup can serve several observations. On
the hubs input, run counting took slightly longer than compact storage
alone. The old grid representation also had faster sequential scans.
Summing its one million node weights took 3.96 ms, compared with 4.72 ms
now. A random-order SSD candidate sweep on that grid improved from
245.73 to 181.13 ms. These sweeps exclude basin assignment and path tracing.

On this build edge records shrank from 24 to 16 bytes and edge references
from eight to four. For one million nodes and five million edges the
optional reverse index uses 26.70 MiB of array payload, down from 45.78 MiB.
The median time to build it fell from 63.95 to 38.71 ms on the ordered grid.

## Choosing the inline capacity

The [capacity trials](capacity.csv) keep the same compact edges, lookup
threshold and run counting. Each workload column reports resident MiB.

| IDs per node | Node bytes | Grid | Shuffled grid | Walk | Ring | Hubs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 40 | 194.37 | 199.00 | 47.66 | 102.93 | 106.06 |
| 4 | 48 | 201.99 | 201.99 | 46.28 | 110.56 | 106.68 |
| 6 | 48 | 170.71 | 156.34 | 39.09 | 110.56 | 104.10 |
| 7 | 48 | 170.71 | 156.34 | 39.09 | 110.56 | 105.17 |
| 8 | 56 | 163.97 | 163.97 | 41.07 | 118.32 | 107.12 |

Seven is the largest capacity that fits in 48 bytes on this build. It
avoids a separate allocation for all five neighbors in either grid and
for most sites in the walk. Two works well for the ring but forces all
grid nodes to allocate. Eight costs another eight bytes per node. The
ordered grid happened to use less resident memory with eight, illustrating
why the allocator-dependent RSS and the node size both matter.

## Choosing the lookup threshold

The [lookup trials](lookup.csv) vary the maximum number of destinations
searched linearly. The lookup sweep reads each distinct edge once by a
randomly ordered pair of internal node indices.

| Workload | Linear limit | MiB | Build | Lookup sweep |
| --- | ---: | ---: | ---: | ---: |
| Hubs | 8 | 105.17 | 923.13 | 615.42 |
| Hubs | 24 | 59.68 | 580.87 | 642.13 |
| Hubs | 32 | 56.42 | 583.03 | 617.04 |
| Degree 24 | 8 | 58.86 | 1575.46 | 387.50 |
| Degree 24 | 24 | 32.85 | 1815.00 | 486.22 |
| Degree 24 | 32 | 32.85 | 1752.17 | 496.59 |
| Degree 32 | 8 | 105.36 | 2264.01 | 573.82 |
| Degree 32 | 24 | 103.04 | 2810.57 | 619.34 |
| Degree 32 | 32 | 46.85 | 3132.56 | 881.78 |

Delaying the hash index saves memory and construction time on hubs. For
repeated shuffled trips with 24 or 32 destinations per source, the added
scans cost time during both ingestion and later pair lookups. The current
limit of eight bounds these scans and favors repeated pair queries. The
inline capacity and lookup threshold can be tuned independently.
