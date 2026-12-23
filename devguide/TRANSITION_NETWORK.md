# TransitionNetwork

**Design decision.** A transition contributes one visit to its source and one
count to its directed edge. Reaching the target creates a node if needed.
Its weight increases only when it acts as a source or receives an explicit visit.

## What the graph represents

A microstate is a region of the chosen coordinate space. The caller identifies
these regions by integer IDs or string labels. All trajectories
share the same state definitions and sampling interval $\Delta t$.
The graph stores integer IDs and any associated labels. It makes no
assumption about equilibrium, reversibility or Markovianity.

$$
G(\Delta t) = (V, E, \{w_i\}_{i\in V}, \{w_{i\to j}\}_{(i,j)\in E}).
$$

Each node represents a microstate. Each edge represents an ordered pair of
states, including self-loops. Repeated observations accumulate integer counts
on the same edge. The reverse direction has its own count and may be absent.

## Construction and growth

Omit trajectories to start with an empty network. The sampling interval
`dt` must be finite and positive. It defaults to 1 in reduced units and may
also be a physical time quantity. Inputs can be a 1D sequence, a list
of sequences of different lengths, or a 2D array with one trajectory per row.
State IDs need not be consecutive. The Python interface accepts IDs from 0
through $2^{63}-1$ and reserves `-1` for a gap.

Pass numeric NumPy arrays directly. A two-dimensional input crosses the
Python boundary as one matrix. Rust reads whole rows in blocks of up to
65,536 values and splits longer rows without losing the boundary pair.
Views with reversed or non-contiguous strides preserve logical order.
Aligned, native-endian `int32`, `uint32` and `int64` arrays need only the
bounded counting buffer. Python checks unsigned 64-bit values before
viewing them as signed IDs. Smaller, unaligned or non-native arrays may
need a conversion. The input width is independent of the graph storage mode.

For ragged inputs Rust borrows one array at a time, including when several
rows share the same NumPy base. This avoids accumulating simultaneous
borrows of all row views. Ordinary Python integers bypass repeated
`Integral` checks. Boolean values remain invalid.

| Operation | Effect |
| --- | --- |
| `TransitionNetwork(dt=...)` | Start with no nodes or edges. |
| `TransitionNetwork(trajectories, dt=...)` | Start empty and process each trajectory independently. |
| `add_transition(i, j, weight=1)` | Resolve registered labels, create missing numeric endpoints and the directed edge, then add `weight` to $w_i$ and $w_{i\to j}$. |
| `add_visit(i, weight=1)` | Resolve a registered label or create a missing numeric node, then add `weight` to $w_i$ alone. |
| `add_trajectories(trajectories)` | Count adjacent pairs within each new trajectory, resetting the predecessor at every start. |
| `extend_trajectory(trajectory)` | Continue the last trajectory with new frames, including the pair across the block boundary when both endpoints are valid. |

The optional nonnegative integer `weight` expresses multiplicity. For example,
`add_transition(4, 4, weight=3)` adds three visits to node 4 and three
transitions to its self-loop. A zero increment registers any missing nodes
and edge with zero weight. An update that would exceed the unsigned 64-bit
visit total raises `OverflowError` before modifying the graph.
These operations cover ordinary construction and aggregated counts. Direct
topology edits through `add_node` and `add_edge` are deferred.

Manual updates preserve the last trajectory endpoint and the input counters
`n_frames` and `n_trajectories`. Calling `extend_trajectory` before any trajectory
has been supplied starts the first trajectory. A single frame registers its
state even if it never becomes a source.

### Storage modes

The keyword-only `storage` argument selects the representation for one graph.
The read-only `net.storage` property reports the active mode. Node weights,
frame counts and global totals use `u64` in every mode. Public IDs keep the
same range. Rust selects a specialization of `Graph<I, W>` at the Python
boundary, so the inner loops have fixed index and edge weight types.

| Mode | Reference type | Edge count | Node bytes | Edge bytes |
| --- | --- | --- | ---: | ---: |
| `standard` (default) | `u32` | `u64` | 48 | 16 |
| `compact` | `u32` | `u32` | 48 | 12 |
| `large` | `u64` | `u64` | 80 | 24 |

Record sizes are for the measured x86-64 build. They exclude lookup tables,
external lists and spare capacity. A smaller node counter would leave the
node size unchanged due to alignment. See the [storage measurements](../benchmarks/layout/README.md#storage-modes).

- Choose `standard` for general use, including heavy aggregation.
- Choose `compact` to save four bytes per edge when each count fits in
  $2^{32}-1$. The total number of transitions may exceed that limit.
- Choose `large` for more than $2^{32}$ distinct nodes or directed edges.
  The two limits apply independently. Zero-weight records occupy slots.
  Address space and available memory still constrain the graph.

`net.to_storage(storage)` returns an independent graph even when the selected
mode already matches. It preserves the node and edge order, labels, counts,
sampling interval, trajectory endpoint and presence of the incoming index.
Allow memory for both graphs during conversion. Copies, grouping and removal
preserve the active storage mode. Widen explicitly before a large merge.

```python
from metabasis import TransitionNetwork

net = TransitionNetwork(storage="compact")
net.add_transition(0, 2, 3_000_000_000)
net.add_transition(1, 2, 2_000_000_000)
assert net.n_transitions == 5_000_000_000
wide = net.to_storage("standard")
wide.group_nodes([0, 1])
assert wide.edge_weight(0, 2) == 5_000_000_000
assert net.storage == "compact" and net.n_edges == 2
```

An unrepresentable update, merge or conversion raises `OverflowError` and
leaves the original graph intact. For compact batches, the maximum existing
edge weight plus the batch length bounds each resulting count. If this
bound might exceed the limit, a preliminary pass counts increments for
pairs at risk, including the continuation pair. The pass resolves known
labels and respects gaps and independent rows. Before a merge, the total
transition count and the maximum number of old edges per merged pair give
similar bounds. When necessary, Rust checks sums for affected pairs in a
temporary table before editing the graph.

### Unique node labels

Each node has a public integer ID and may have one unique string label
within its network. Labels are case-sensitive, nonblank Unicode strings.
Matching is exact, including spaces. The string `"1"` and the ID `1` are
distinct references.

The constructor, `add_trajectories` and `extend_trajectory` register new
labels automatically. Each string denotes the label of a state. The first
occurrence assigns the smallest free nonnegative integer ID, starting at
zero. All rows in one call share a label dictionary. Existing bindings are
reused, including labels assigned with `set_label`. Repeated labels in
consecutive frames count as self-loops.

```python
from metabasis import TransitionNetwork

net = TransitionNetwork(["a", "b", "b", "d"])
assert net.labels == {0: "a", 1: "b", 2: "d"}
assert net.edge_weights == {(0, 1): 1, (1, 1): 1, (1, 2): 1}
assert net.node_weight("d") == 0
net.add_trajectories([["b", "a"], ["d", "b"]])
assert net.edge_weight("b", "d") == 1  # No transition across rows
```

In mixed inputs all explicit integer IDs in the batch are reserved before
assigning new IDs. For example, `["a", 0, "a"]` assigns ID 1 to `"a"`.
Later calls interpret an integer as its current public ID. When streaming
mixed data, supply consistent IDs across calls. The integer `-1` is a gap,
while the string `"-1"` is a label. Use a Python sequence or a NumPy array
with `dtype=object` to preserve mixed types. A NumPy Unicode array converts
every element to a string before Metabasis receives it.

| Operation | Effect |
| --- | --- |
| `set_label(node, label)` | Assign or rename a known node. Reusing its own label is safe. A conflict raises `ValueError` and preserves both bindings. |
| `get_id(label)` | Return the integer ID for a registered label. |
| `get_label(node)` | Return the label or `None` for an unlabeled node. |
| `labels` | Return a snapshot of the ID-to-label mapping for labeled nodes only. |
| `remove_label(node)` | Release a known node's label if present. |
| `clear_labels()` | Release both indexes. Counts and topology are unchanged. |

Pass IDs or registered labels to `add_visit`, `add_transition`, local
queries, rankings, removal and grouping. A selection may mix both forms.
Outside trajectory input, an unknown label raises `KeyError` before a
manual update or query can change the graph.
Rankings, neighbors and count dictionaries always return numeric IDs.

```python
from metabasis import TransitionNetwork

net = TransitionNetwork([42, 73, 42])
net.set_label(42, "A")
net.set_label(73, "B")
net.add_transition("A", 73)
assert net.heaviest_out_edge("A") == (73, 2)
assert net.get_id("B") == 73
net.set_label("A", "C")
assert net.get_label(42) == "C"
coarse = net.group_nodes(["C", 73], new_id="B", in_place=False)
assert coarse.labels == {73: "B"}
```

Labels follow surviving public IDs across compaction. Grouping keeps the
label of the chosen member. A fresh group ID starts unlabeled. Labels of
absorbed or removed IDs become available again. Copies and grouped graphs
have independent mappings. Changing a label preserves the incoming index
and trajectory endpoint.

Python encodes each distinct string in a batch once, using temporary
integer codes below `-1`. Rust checks counts for overflow before registering
labels, resolves the dictionary to public IDs, and decodes each chunk before
the regular integer counter runs. Purely numeric batches bypass label
registration and decoding. The graph keeps the label bindings and counts
without retaining the input sequences.

Rust stores two sparse hash maps, keyed by ID and by label, in one optional
allocation. Both share each immutable string through `Arc<str>`. A network
without labels uses one extra pointer (8 bytes on the measured platform)
and no additional space per node. Lookup takes constant expected time in
the number of nodes, with string hashing proportional to the label length.

An isolated Linux x86-64 measurement of the Rust label indexes used names
of the form `state_000042` and evenly spaced IDs among one million nodes.
Median increases in process RSS over three fresh runs were 1.32 MiB for
10,000 labels, 10.91 MiB for 100,000 and 145.86 MiB for one million.
These estimates include both lookup directions and allocator capacity.
Longer UTF-8 strings and different hash table capacities change the cost.

### Why count the source

Each continuous segment contributes one transition for each adjacent pair.
The final observation has no successor and contributes no automatic visit.
A state seen only as a destination has weight zero. A singleton segment
contributes no transition or automatic visit. A gap clears the predecessor,
even at a block boundary. For example, `[1, -1, 2]` contributes no edge.

Consider the same trajectory supplied in three ways.

```python
from metabasis import TransitionNetwork

whole = TransitionNetwork([1, 2, 3, 3, 2, 3, 2, 1, 1])

# Independent fragments share exactly one observation at the cut.
fragments = TransitionNetwork([[1, 2, 3, 3], [3, 2, 3, 2, 1, 1]])

# Continuation remembers the previous endpoint. Supply only new frames.
stream = TransitionNetwork([1, 2, 3, 3])
stream.extend_trajectory([2, 3, 2, 1, 1])

assert whole.node_weights == fragments.node_weights == stream.node_weights
assert whole.edge_weights == fragments.edge_weights == stream.edge_weights
```

All three constructions give the same weights.

| Source | Node weight | Outgoing counts by target |
| --- | ---: | --- |
| 1 | 2 | `{1: 1, 2: 1}` |
| 2 | 3 | `{1: 1, 3: 2}` |
| 3 | 3 | `{2: 2, 3: 1}` |

The shared observation ends the first fragment and starts the second.
It contributes a visit only in the second fragment. Each of the eight pairs
appears exactly once. Repeating that endpoint in `extend_trajectory` would
add a spurious self-loop. Splitting into independent fragments without overlap
would lose the boundary pair. Input frame and trajectory totals can differ
even when graph weights agree.

## Invariants and empirical probabilities

Let $s_i=\sum_j w_{i\to j}$ be the outgoing strength and $v_i$ the sum of
explicit visits added with `add_visit`. Let $W_V$ and $W_E$ denote the total
node and edge weights.

$$
w_i=s_i+v_i,\qquad
W_V=\sum_i w_i=W_E+\sum_i v_i,\qquad W_E=\sum_i s_i.
$$

The properties `n_visits` and `n_transitions` report $W_V$ and $W_E$ respectively.
For trajectory input alone, $v_i=0$ for all states. With $M$ valid frames
(`n_frames`) across $R$ nonempty continuous segments, $W_V=W_E=M-R$.
The input frame count includes segment endpoints and therefore differs from
the normalization constant.

Compute probabilities on demand. In the column convention of
[Prada-Gracia et al. (2009)](https://doi.org/10.1371/journal.pcbi.1000415),
the first subscript of $P_{ji}$ denotes the destination.

$$
P_i^{\mathrm{obs}}=\frac{w_i}{W_V}\quad (W_V>0),\qquad
P_{ji}^{\mathrm{obs}}=P(j\mid i)=\frac{w_{i\to j}}{s_i}\quad (s_i>0).
$$

For example, after `add_transition(1, 2, weight=3)` and `add_visit(1)` on an
empty network, $w_1=4$, $w_2=0$ and $s_1=3$. The estimated probability
$P(2\mid 1)$ remains 1. An independent visit supplies no successor information.
When $s_i=0$, the conditional distribution is undefined and
`transition_probabilities` omits that source. When $W_V=0$,
`node_probabilities` returns an empty dictionary. Empirical node probabilities
need not be stationary probabilities.

## Why a sparse graph in Rust

The workload combines incremental construction, repeated local queries and
traversal in both directions. A trajectory can introduce new states at any
time. Storage should scale with observed states and edges, independently of
the largest input ID.

- **Stable indices during growth.** A direct lookup table maps densely
  populated low IDs to node positions. A hash map holds the other IDs.
  Growth is bounded by the number of observed nodes. Above 1,024 slots,
  the new table must be at least one third occupied. Failed growth attempts
  wait for roughly one third more nodes before retrying. Migration between
  the two structures preserves node positions, even for a mixture of small
  IDs and isolated very large IDs. Nodes and edges live in growable Rust
  vectors. Each node
  holds its ID, weight and a list of outgoing edge IDs. These indices
  survive buffer reallocations. Grouping and removal can renumber internal
  indices. Use public IDs across edits.
- **Edge references.** Both endpoints in an edge record, IDs in
  outgoing and incoming lists and the keys and values of the edge lookup
  index use the reference type selected by the storage mode.
  The public ID map and working indices use `usize` for positions. Before
  ingestion the frame count bounds the possible increase in each array.
  Only batches that might exceed either limit need a pass to count distinct
  additions, using temporary sets for the affected records.
- **Short outgoing lists.** A node holds up to seven edge IDs inline. The
  eighth moves the list to a growable vector. After grouping or removal,
  short lists move back into their nodes. Even isolated nodes pay for
  the inline space.
- **Local lookup.** The current implementation scans up to eight outgoing
  entries. Adding a ninth target puts that source's edges into a hash index.
  This bounds the scan and saves index storage for small neighborhoods.
  The threshold is a tuning parameter, independent of the counting rules.
- **Explicit weights.** Each node and edge stores a counter. The node counter
  costs 8 bytes per state, about 7.6 MiB per million states. It makes repeated
  weight queries inexpensive and preserves independent visits that cannot be
  reconstructed from edges. Maintain $W_V$ and $W_E$ as counts change.
  Computing probabilities on demand avoids stale normalized values.
- **Optional incoming index.** The first valid `in_edges(target)` query or
  an explicit `build_incoming_index()` builds two contiguous arrays. For
  compact target index `j`, the slice `edge_ids[offsets[j]:offsets[j+1]]`
  references the same edge records as the outgoing lists. Building the
  index counts the edges by target, takes prefix sums, then fills each row
  in edge insertion order. The offsets double as temporary write cursors.
  On a 64-bit host this costs `8 × (nodes + 1) + reference_bytes × edges`
  bytes of array payload, with four bytes per reference in `compact` and
  `standard`, eight in `large`. Offsets use `usize` to hold the end position.
  This does not assume reciprocity or create reverse transitions.
- **Streaming.** Python validates IDs, shapes and time units. Rust processes
  bounded blocks outside the GIL and keeps the last valid endpoint for
  continuation until a gap or a new trajectory resets it. For a run of
  $r$ identical states it resolves the state once, records the transition
  from the previous endpoint if present and adds $r-1$ self-loops in one
  update. Splitting a run across blocks preserves the boundary self-loop.
  Analyses of memory or other lag times require the original trajectories
  or additional statistics.

| Operation | Expected cost |
| --- | --- |
| Store the graph | $O(\lvert V\rvert+\lvert E\rvert)$ space |
| Add a visit or transition | $O(1)$ amortized time |
| Read a single node or edge weight | $O(1)$ time |
| Enumerate outgoing or indexed incoming neighbors | $O(k)$ time for degree $k$ |
| Build the incoming index | $O(\lvert V\rvert + \lvert E\rvert)$ time and space |
| Process $M$ input frames | $O(M)$ amortized time |
| Group, remove a batch of nodes or copy the network | $O(\lvert V\rvert + \lvert E\rvert)$ expected time |

Dense matrices allocate space for every pair of states. Sparse matrices are
useful as derived views for solvers. The graph lets construction grow individual
neighborhoods without rebuilding a compressed matrix. NetworkX offers general
graph algorithms and a useful independent reference. Owning the Rust storage
keeps counting and traversal in native code and avoids a required Python graph
copy. In return, Metabasis must maintain the indices and test their consistency
as the graph grows.

### Managing incoming queries

`has_incoming_index` reports whether the index is available. Repeated builds
and calls to `drop_incoming_index()` are safe. Dropping the index releases
its buffers and leaves all counts intact. An existing node or edge weight
can change without invalidating the index. Inserting any new node or edge,
even with zero weight, invalidates it. A rebuilt graph starts without an index.

When possible, finish inserting a batch of new edges before querying
predecessors. Alternating topology changes and `in_edges` queries can
trigger repeated full builds. A future algorithm that needs only total
incoming weights can accumulate them in a single edge pass.

### Measurements behind the decision

The [first Rust storage experiment](../benchmarks/layout/RESULTS.md) compared six
layouts across five synthetic workloads. On a grid with one million nodes,
five million edges and 10,998,921 transitions, the median of five runs on
one CPU gave the following results. Memory is the increase in resident
memory after counting. The SSD step selects the strongest non-self edge
per node and compares source and target weights.

| Layout | MiB | Build (ms) | Sum all node weights (ms) | SSD step (ms) |
| --- | ---: | ---: | ---: | ---: |
| Inline weight, eager incoming lists | 362.3 | 1120.1 | 6.63 | 57.82 |
| **Inline weight, outgoing lists only** | **263.1** | **937.5** | **3.94** | **45.58** |
| Separate weight vector, outgoing lists only | 263.1 | 974.0 | 0.84 | 46.30 |
| Recomputed weight, outgoing lists only | 255.4 | 951.0 | 24.78 | 72.00 |

Keeping the counter inside the node favored construction on both million-node
inputs and performed similarly to a separate vector in the SSD step. The
vector has a clear advantage for repeated weight-only scans. Computing each
weight on access saved only 7.63 MiB per million nodes and made the SSD
step about 40 times slower on the workload with highly connected targets.
Explicit visits would also need separate storage. Node weights therefore
remain allocated throughout the life of a node.

Removing permanent incoming lists reduced resident memory by 27.4% and
construction time by 16.3% on this grid. The original optional index used
`8 × (nodes + edges + 1)` bytes of array payload on a 64-bit platform,
45.78 MiB here. In the separate-vector benchmark its build cost varied
from 63 to 307 ms when the same segments were shuffled. On the inline
layout the same shuffle changed the SSD step from 45.58 to 193.5 ms.
Data locality warrants separate measurements on representative trajectories.

The [internal reference experiment](../benchmarks/layout/COMPACT.md) repeated
the comparison with the chosen weight and incoming index policy. The table
compares layouts before the adaptive public ID index was introduced.
Values are medians of three runs on one CPU. RSS excludes the input and the
optional incoming index. The SSD column times one candidate per source in
internal node order.

| Synthetic input | RSS (MiB), before → after | Build (ms), before → after | SSD step (ms), before → after |
| --- | ---: | ---: | ---: |
| Million-node grid | 263.1 → 170.7 | 990 → 719 | 39.1 → 44.2 |
| Same segments shuffled | 273.0 → 156.3 | 2062 → 1361 | 194.8 → 152.7 |
| Continuous walk, ten million transitions | 64.4 → 39.1 | 869 → 440 | 29.1 → 22.8 |

Seven inline edge IDs fit in the same node size as six on the test host.
The larger node slows sequential weight reads. The smaller edge records
and reduced indirection benefit the shuffled and continuous cases. The
optional incoming index now uses 26.70 MiB of array payload on either grid.
Delaying hash lookup beyond eight destinations saved memory on highly
connected graphs but slowed repeated random pair queries at degrees 24
and 32, so the lookup threshold stays at eight.

### Python API measurements

The [API benchmark](../benchmarks/network_operations.py) includes validation
and native counting on synthetic inputs. Run a case with
`python -m benchmarks.network_operations matrix`. The table gives medians of
three fresh processes pinned to CPU 9 on the same x86-64 host, using Python
3.14 and standard storage. The matrix baseline comes from the review that
preceded the implementation. The other baselines were rerun on the saved
extension. The grid has seven entries per segment and differs from the
earlier native grid benchmark.

| Case | Input | Before (ms) | After (ms) |
| --- | --- | ---: | ---: |
| `matrix` | 100,000 independent rows of ten int64 observations | 25,018 | 29 |
| `list` | One million Python integers | 665 | 136 |
| `int32` | Ten million observations | 455 | 207 |
| `grid` | One million states and five million edges | 595 | 266 |
| `shuffle` | Same grid segments in random order | 1,260 | 843 |
| `sparse` | Same grid with widely spaced IDs | 605 | 599 |

The additional peak RSS for `int32` dropped from about 78 to 1.5 MiB.
Resident memory after counting the grid fell from 172 to 134 MiB.
Temporary allocations during growth can still raise the peak. In a separate
ten-million-frame walk the final RSS increase fell from 48.6 to 33.7 MiB while
the peak increase rose from 48.4 to 57.0 MiB. These process measurements include
allocator effects and sampling differences.

The `edits` case merges 100 disjoint pairs in a network of 100,000 nodes
and 500,000 edges. Repeated single-group edits took 1,271 ms, building an
independent network took 22 ms and one in-place batch took 13 ms. The `sweep` case
compares every chosen ID against individual Python calls. Median time
over five sweeps fell from 77 to 9 ms, including conversion to a Python list.

## Editing and copying the graph

### Grouping

`group_nodes(nodes, *, new_id=None, new_ids=None, in_place=True)` accepts
integer IDs, registered labels or a mix of both.

| Input | Optional replacement | Effect |
| --- | --- | --- |
| `[0, 1]` | `new_id=10` | Merge one group |
| `[[0, 1], [2, 3]]` | `new_ids=[10, 20]` | Merge disjoint groups in one pass |

With the default `in_place=True`, the method validates the full batch,
updates the network and returns `None`. With `in_place=False`, it returns
an independent network and preserves the original, including its incoming
index. An empty batch `[]` merges no nodes in either mode.

Each group must be nonempty and defaults to its first supplied ID. Use
`new_id` only with a flat sequence and `new_ids` only with nested groups,
one ID per group. A replacement ID can be a group member or a fresh ID.
Groups must be disjoint and resulting IDs distinct. Unlisted nodes retain
their IDs. A group occupies the position of its earliest observed member
in `original_ids`.

For a map $f$ from current IDs to aggregate IDs, the new counts are

$$
w'_a = \sum_{i:f(i)=a} w_i, \qquad
w'_{a\to b} = \sum_{i:f(i)=a}\sum_{j:f(j)=b} w_{i\to j}.
$$

Map both ends of every directed edge. This accumulates repeated incoming
and outgoing edges and converts internal transitions to self-loops. Each
explicit visit contributes once. Both count totals are preserved, and
probabilities are computed from the aggregated counts.

```python
from metabasis import TransitionNetwork

net = TransitionNetwork([0, 1, 2, 2, 3, 2, 1, 2])
coarse = net.group_nodes([[0, 1], [2, 3]], new_ids=[10, 20], in_place=False)
assert net.n_nodes == 4
assert coarse.node_weights == {10: 3, 20: 4}
assert coarse.edge_weights == {(10, 10): 1, (10, 20): 2, (20, 20): 3, (20, 10): 1}

edited = net.copy()
edited.group_nodes([[0, 1], [2, 3]], new_ids=[10, 20], in_place=True)
assert edited.edge_weights == coarse.edge_weights
assert edited.ascent_candidates().tolist() == [20, 20]

net.group_nodes([0, 1], new_id=0)
reference = TransitionNetwork([0, 0, 2, 2, 3, 2, 0, 2])
assert net.node_weights == reference.node_weights
assert net.edge_weights == reference.edge_weights
```

### Removal

`remove_nodes(nodes)` removes the specified set $D$ in place, including
all visits on those nodes and every incident edge. A surviving source
$i$ loses exactly the visits associated with its removed outgoing edges.

$$
w'_i = w_i - \sum_{j\in D} w_{i\to j}, \qquad
w'_{i\to j} = w_{i\to j}\quad (i,j\notin D).
$$

An edge from a removed source does not affect the surviving target's
weight. A removed self-loop disappears once. Explicit visits on surviving
nodes remain, as do surviving nodes whose weights fall to zero. For
trajectory counts, removal has the same effect as replacing the removed
states with gaps. Deleting state 2 from `[1, 2, 3]` creates no edge from
1 to 3. Repeated removal IDs in a single request are ignored.

### Continuation, storage and copying

Grouping remaps the last trajectory endpoint. Removing it breaks continuity.
Further additions use the current public IDs. Supplying an ID that has
disappeared creates a new node. The sampling interval and historical
`n_frames` and `n_trajectories` are preserved by edits, while `n_visits`
and `n_transitions` reflect current counts.

Rust validates the full edit before changing counts. In-place edits compact
the existing node and edge buffers in their original order, updating the
lookup tables and reusing outgoing lists. The old-to-new mapping costs
one machine word per old node. Changed neighborhoods can require new
capacity. Oversized buffers shrink after extensive removal. Use one batch
where possible to avoid multiple passes over the same edges.

`group_nodes(..., in_place=False)` builds a separate graph directly from the
mapping and streams the original edge records once after validation. Both
networks then occupy memory. The result builds its own incoming index on demand. Use
`net.copy()` or `copy.deepcopy(net)` for independent copies, including
the endpoint, time quantity and any existing incoming index.

Grouping marks rows that absorb multiple nodes. When rebuilding the edge
list, only an edge touching a marked row needs a lookup for a possible
duplicate. This uses one temporary byte per resulting node on top of the
row mapping. The graph still visits every edge. Removing nodes needs no
duplicate check. Enabling tracking adds a pass over the original catalogue
to each batch of edits.

## File access and microstate tracking

The [h5mtb I/O guide](IO.md) describes saving and restoring this graph,
querying a read-only snapshot on disk and counting trajectories from files.
The graph retains the last endpoint for continuation. Archiving the full
sequence of observations requires supplying it separately.

The construction option [`track_microstates=True`](IO.md#mapping-contract)
keeps an assignment from original microstates to current public node IDs.
Grouping composes the assignment, removal maps affected states to a gap
and copies preserve independent assignments. Tracking defaults to off.
The existing `original_ids` property continues to report **current** public
IDs in row order. The source catalogue is separate.

The Rust graph starts with either disabled tracking or an implicit identity
map. The first edit freezes the source IDs, lookup and labels. Each source
then holds one current row or a removal marker. `node_for_microstate`
resolves a single source ID or label. `project_states` returns a new array
of current IDs with gaps in place of removed states. The graph and a
read-only file view support both operations. A saved graph retains the
mapping even without a trajectory archive.

### Reverse assignment

`source_id(state)` returns the original numeric ID for a source reference.
`microstates_of_node(node)` takes a **current** ID or label and returns a
sorted `int64` array of **original** IDs. An unknown current node raises
`KeyError`. A later addition has no original members, even when it reuses
a removed ID. Removed sources keep their original labels for forward
queries and disappear from reverse lookups.

An identity mapping needs no cache. For a frozen catalogue, the first
reverse query or `build_microstate_index()` constructs a compressed list
of source IDs per current row. It reuses the Rust row index implementation
used for incoming edges. Construction scans the assignments twice and
sorts each row. On a 64-bit machine the payload occupies eight bytes per
current row boundary and eight bytes per live source. A lookup copies only
the selected members. Use `has_microstate_index` to inspect the cache and
`drop_microstate_index()` to free it. Merges and removals invalidate the
cache. Counts, labels and graph growth leave its contents valid. Copies and
storage conversions are independent. File snapshots persist the forward
assignments. [Reverse queries in a file view](IO.md#read-only-view)
support an explicit scan or an in-memory cache.

## Bulk queries and iteration

The following methods are available on the graph and on an open file view.
Each selection accepts one-dimensional sequences of public IDs and labels.
A pair query takes two equal-length sequences and zips them in order.
Duplicates stay in place. Unknown nodes raise `KeyError`. Invalid references,
including booleans, raise `ArgumentError`.

| Method | Result |
| --- | --- |
| `get_node_weights(nodes=None)` | `uint64` visits in selection order, or all nodes in row order |
| `get_edge_weights(sources, targets)` | `uint64` counts, zero for a missing edge between known nodes |
| `get_node_probabilities(nodes=None)` | `float64` visit fractions, NaN when total visits are zero |
| `get_transition_probabilities(sources, targets)` | `float64` conditional probabilities, NaN for a source without outgoing mass |
| `iter_nodes()`, `iter_edges()` | Python records of two or three integers |
| `iter_node_blocks()` | Pairs of arrays containing public IDs and weights |
| `iter_edge_blocks()` | Triples of arrays containing source IDs, target IDs and counts |

A zero count with positive outgoing strength has probability zero. An
undefined probability occupies its requested array position as NaN.
The dictionary properties continue to omit undefined distributions.
When total visits equal total transitions, the source weight already
equals its outgoing strength. Otherwise the native probability query
sums outgoing counts once per distinct requested source.

All four iterators take `block_size=65536` as a keyword. The node order
matches `original_ids`. Edge order follows the native edge vector in RAM
and outgoing CSR rows on disk. Compare by endpoint when switching between
representations. Iterators include zero-weight records. They raise
`RuntimeError` on a subsequent read after a graph count or topology edit.
Reading a closed view raises `ValueError`.

The Rust queries borrow contiguous native `int64` input arrays for the
duration of a call. Results own their storage. The graph can move records
when it grows or compacts, so exposing live pointers to its vectors would
leave Python arrays vulnerable to invalidation. Block iteration transfers
only the requested columns and keeps temporary memory bounded.

### Measurements for large selections

Run `OPENBLAS_NUM_THREADS=1 python -m benchmarks.network_queries --cpu 9 --output /tmp/queries.csv`
from the repository root with the optimized extension, selecting a CPU
available on the host. The [recorded results](../benchmarks/network_queries.csv)
use a million-node grid with five million edges and 100,000 sampled requests.
Medians over three runs on one CPU include result construction. Scalar
queries use prebuilt Python lists, batched queries use NumPy arrays.

| Operation | Scalar calls | Batch |
| --- | ---: | ---: |
| 100,000 node weights | 58.54 ms | 5.98 ms |
| 100,000 edge weights | 99.57 ms | 22.44 ms |

The conditional probability batch took 26.28 ms. Traversing all five
million edges in blocks and summing their counts took 40.75 ms with
2.50 MiB of additional sampled RSS. After merging 100 pairs, building
the reverse microstate index took 18.89 ms and 15.26 MiB. Ten thousand
indexed queries of two-member groups took 7.12 ms.

## Ranking by integer weight

| Method | Result |
| --- | --- |
| `heaviest_node(nodes=None)` | Heaviest node ID among the selected IDs or all nodes |
| `nodes_by_weight(nodes=None)` | Selected IDs or all IDs in descending node weight order |
| `heaviest_out_edge(source, include_self=True)` | Pair `(target, count)` for the largest outgoing edge |
| `out_neighbors_by_weight(source, include_self=True)` | Target IDs in descending outgoing edge weight order |

Use `include_self=False` to skip self-loops. Equal weights favor the smaller
public ID. Zero counts are eligible. Empty candidate sets return `None` for
maxima and `[]` for rankings. An unknown ID raises `KeyError`. Maxima use
a linear scan. Ordering $k$ candidates takes $O(k\log k)$ time. Both work
in Rust without exporting the graph's dictionaries.

`ascent_candidates()` returns an independent NumPy `int64` array with one
public target ID per source in `original_ids` order. In one Rust sweep, it
chooses the heaviest **positive** non-self edge and follows it only when the target
node is strictly heavier. Otherwise the candidate is the source itself,
including when the only exits have weight zero. An edge registered with
`add_transition(i, j, weight=0)` is visible in the structural rankings above.
It becomes eligible for ascent upon its first observation. This operation performs a single
step without retries, path tracing or basin assignment.

## Checks for the implementation

The [query tests](../tests/test_network_queries.py) check bulk and scalar
results, reverse assignments, invalid rows and parity with the file view.
The [label tests](../tests/test_node_labels.py) cover uniqueness, mixed
references, independent copies and label lifetimes during edits.
The [input tests](../tests/test_native_input.py) exercise matrix boundaries,
mixed integer widths, shared views, gaps and atomic rejection of overflow.
The [regression tests](../tests/test_transition_network.py) check the examples
above, gaps, terminal states, weighted updates, overflow and agreement between
both adjacency views after growth. The [operation tests](../tests/test_network_operations.py)
compare grouped and filtered counts against independently relabeled and
gapped trajectories, including nonconsecutive IDs, ties, zero counts and
continuation across edits. Run `python -m benchmarks.transition_network`
with the benchmark extra to compare batch and incremental construction against
an independent NetworkX reference. For each gap-free row, the reference counts
sources using `row[:-1]` and registers a new final state with zero weight.
