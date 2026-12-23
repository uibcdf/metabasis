# Metabasis I/O and the h5mtb format

The [TransitionNetwork](TRANSITION_NETWORK.md) API supports snapshots,
partial reads, trajectory archives and optional microstate tracking.
Install the `io` extra to get h5py and hdf5plugin. Text and NumPy input and
in-memory operations work without HDF5. See the [h5mtb 1.0 schema](H5MTB.md) for the field
definitions and [disk benchmarks](#disk-benchmarks-and-defaults) for the
measurements behind the storage choices.

Use **`h5mtb`** as the native Metabasis format, with the extension
**`.h5mtb`**. The name follows the `.h5msm` convention in MolSysMT and
uses the same abbreviation as `import metabasis as mtb` and the `MTB-*`
diagnostic codes. The container is standard HDF5. Metabasis defines the
schema for discrete states and counts. Molecular coordinates and their
mapping to structures stay with consumers such as LandscapeMT.

This guide covers [file operations](#file-operations),
[microstate tracking](#microstates-and-current-nodes),
[local queries](#read-only-view) and [trajectory input](#streaming-trajectory-input).
The [acceptance tests](#delivery-and-acceptance-tests) cover these operations together.

## File operations

| Goal | Operation | Data accessed |
| --- | --- | --- |
| Save the current network | `net.save(path)` | Write an independent snapshot of the graph. |
| Resume work in RAM | `TransitionNetwork.load(path, storage=None)` | Restore the mutable Rust graph directly from saved counts. |
| Inspect a large graph | `TransitionNetwork.open(path)` | Open a read-only view and read selected datasets on demand. |
| Count discrete observations | `TransitionNetwork.from_trajectory_file(path, ...)` | Stream one or more trajectories into a new graph. |
| Archive observations alone | `mtb.io.save_trajectories(path, rows, dt=...)` | Write a self-contained trajectory collection. |
| Read original or projected states | `mtb.io.iter_trajectory_blocks(path, space="microstate")` | Read bounded blocks with trajectory boundaries and position offsets. |
| Check a file | `mtb.io.validate(path, level="basic")` | Check structure or perform a full consistency scan. |

Examples use `import metabasis as mtb`. The distinction between loading
and counting matters. A saved network may
contain explicit visits, manually added transitions, grouped states or
removed nodes. Replaying the original trajectories can produce a different
network. When both are present, `load` and `open` use only the snapshot.
`from_trajectory_file` uses only the trajectories. Report a missing group
explicitly so that a request never silently changes meaning.

### Python interface

```python
from metabasis import TransitionNetwork

net = TransitionNetwork([0, 1, 2], dt="2 ps")
net.add_visit(1, weight=4)
net.save("walk.h5mtb")

restored = TransitionNetwork.load("walk.h5mtb", storage="compact")
restored.extend_trajectory([3, 4])
assert restored.edge_weight(2, 3) == 1
assert restored.node_weight(1) == 5

with TransitionNetwork.open("walk.h5mtb") as view:
    assert view.node_weight(2) == 0
    assert view.out_edges(1) == {2: 1}
    editable = view.load()
```

`load` defaults to the saved storage mode and restores any saved microstate
mapping, even in a graph-only file. A requested mode must fit all
nodes, edges and counts. Check limits while loading directly into the
chosen representation. Avoid allocating a second complete graph. A network
returned by `view.load()` remains usable after the view closes.

### Safe writes and validation

Use keyword-only `overwrite=False` for both writers. A save publishes a
complete new file. Never modify the destination in place. Both writers
accept `compression="auto"` and `checksum=False`. The graph writer also
accepts `include_incoming=False`, independent of any cached index in RAM.
The [storage policy](#disk-benchmarks-and-defaults) defines automatic
selection and fallback.

1. Validate arguments, filter availability and the archive relationship.
   If the destination exists, refuse replacement by default. With
   `overwrite=True`, replace the whole file and report any optional groups
   that would be dropped before publication. A graph loaded from a combined
   file owns no trajectory data. To retain those rows, supply them explicitly
   as a stream from the old file, or save the graph to a different path.
2. Write a unique temporary file in the destination directory. Finish
   indexes and metadata, flush, close and reopen for structural validation.
   Check totals while writing. Sync the completed file before publication.
3. Use an atomic no-clobber publication when overwrite is disabled, including
   if another writer created the destination during the save. For explicit
   replacement use an atomic replace on the same filesystem. Sync the
   containing directory where supported. Before publication, failure leaves
   the old file intact. Clean up only temporary paths owned by this writer.
   Report a post-publication sync failure distinctly.

The first version supports a single writer per destination. Live mutation
of an open file and concurrent append are outside this contract. Block
streaming into a new file is supported. Allow for both old and new files
and any temporary index runs when planning disk space.

Use [basic and full validation](H5MTB.md#validation-contract) with separate
network and trajectory scopes. Expose optional Fletcher32 checksums for
losslessly chunked datasets. Keep them opt-in pending compatibility and
throughput measurements. Checksums complement the scientific invariants.

## Microstates and current nodes

A **microstate** identifies a state in the original discretization. A
**node** identifies a state in the current graph. A node can represent one
microstate, several microstates or a manually added state. A CSR row is a
storage position that can change on any edit. Public IDs and rows must
remain distinct throughout I/O.

Enable tracking with `track_microstates=True` at construction, including
`from_trajectory_file`. The default is `False`. The default graph pays
no per-state tracking cost. Tracking retains the source state catalogue
and the current assignment, without retaining any frames. Archiving
observations is an independent choice.

### Mapping contract

For each source microstate $s$, keep one value $M(s)$, its current public
node ID or the gap marker $-1$ if its node has been removed. The map can
be many-to-one. Unknown source states raise `KeyError`. A known but removed
state returns `-1`. An input gap always stays a gap.

Expose `net.track_microstates` as a read-only flag.
`net.node_for_microstate(state)` resolves an original ID or label.
`net.project_states(block)` returns a new one-dimensional `int64` array
of equal length. Both operations require tracking and leave the network
unchanged. A disabled map cannot be reconstructed from grouped counts.

- **Construction and growth.** Begin with the identity map. While the
  network is unedited, new nodes join the source catalogue, including
  nodes created manually. The first grouping, removal or explicit label
  edit freezes the source IDs and labels as they stood before that edit.
  Empty edits and failed operations leave tracking unchanged.
- **Grouping.** If the edit maps current nodes through $g$, update
  $M'(s)=g(M(s))$ with $g(-1)=-1$. Apply all groups simultaneously.
  A survivor's ID or a fresh ID gives the same partition.
- **Removal.** Set every affected assignment to `-1`. Preserve positions,
  so the neighbors of a removed state never become an observed transition.
  Reusing the old ID or label later cannot revive that assignment.
- **Later additions.** Existing mutation methods continue to use current
  node IDs and labels. New nodes after the catalogue freezes have no
  original members. For further observations in the original space,
  explicitly project them first, for example
  `net.extend_trajectory(net.project_states(block))`. An unseen source state
  needs a revised source assignment. Never guess its group from its ID.
- **Copies and errors.** A copy, a storage conversion or grouping with
  `in_place=False` preserves independent tracking. Validate the graph and
  mapping together before committing an edit. Renaming a current node
  leaves its source names unchanged.

Use the edit's old-to-new row table in Rust to update assignments. An
identity map can remain implicit until the first edit. After that, allow
$O(S)$ storage and at most one pass over $S$ original states per batch,
independent of the frame count. The in-memory map uses `usize` rows with `usize::MAX` for removal,
leaving the full 32-bit row range available on 64-bit hosts. Keep only the current composition. Historical
partitions can be saved separately by future analyses.

### Worked example

```python
from metabasis import TransitionNetwork

states = [0, 1, 2, 2, 3, 2, 1, 2]
net = TransitionNetwork(states, track_microstates=True)
net.group_nodes([0, 1], new_id=0)
assert net.project_states(states).tolist() == [0, 0, 2, 2, 3, 2, 0, 2]

net.group_nodes([0, 3], new_id=10)
net.remove_nodes([2])
assert net.node_for_microstate(1) == 10
assert net.node_for_microstate(2) == -1
assert net.project_states(states).tolist() == [10, 10, -1, -1, 10, -1, 10, -1]
assert net.edge_weights == {(10, 10): 1}
net.add_visit(2)
assert net.node_for_microstate(2) == -1
```

Just before `add_visit`, the graph and the projected rows give the same
node and edge counts. The edited graph still reports eight historical
frames. Counting the projected sequence reports four valid frames. Manual
updates, later growth and partial archives can also change the counts.
If every source is removed, projection yields only gaps and the edited
graph can be empty. The ordinary constructor still requires at least one
observed state when given trajectories.

### Optional trajectories

The in-memory graph retains counts and the continuation endpoint. It cannot
recover the order of past frames. Saving the graph alone must always work,
including for an empty network or one built entirely from aggregate counts.

The `trajectories=` argument supplies observations explicitly.
A file can hold the snapshot alone, the snapshot with trajectories, or a
trajectory collection for later counting. Keep the trajectory collection
self-contained, including its own state labels and sampling interval.
When both groups exist, the writer records one declared relationship.

| `relation` | Meaning | Projection into the current graph |
| --- | --- | --- |
| `"independent"` (default) | The caller associates no common state assignment. | Reject projection. Original replay remains available. |
| `"identity"` | Each observed state already names the corresponding current node. | Verify IDs and supplied labels against current nodes. |
| `"mapped"` | Observations use the tracked original catalogue. | Resolve original IDs or labels and apply the saved assignment. |

The writer validates every linked state and requires compatible sampling
intervals. A valid mapping makes no claim about completeness of the
counts. Matching IDs, names or frame counts alone cannot establish
provenance. A graph-only file can retain a map without any trajectory
relationship. A file with only trajectories needs neither a map nor a
relationship.

```python
from metabasis import TransitionNetwork

rows = [["a", "b", "b"], ["c", "a"]]
net = TransitionNetwork(rows, dt="1 ps", track_microstates=True)
net.group_nodes(["a", "b"], new_id="a")
net.save("experiment.h5mtb", trajectories=rows, relation="mapped")

coarse = TransitionNetwork.load("experiment.h5mtb")
original = TransitionNetwork.from_trajectory_file("experiment.h5mtb")
assert coarse.n_nodes == 2
assert original.n_nodes == 3
assert coarse.node_for_microstate("b") == coarse.get_id("a")
assert original.edge_weight("a", "b") == 1
```

Raw rows supplied to `save` inherit the network's sampling interval. An
independent collection with its own interval preserves it. In this example
the original label `"b"` still identifies a microstate after grouping.
`space="network"` in the block iterator yields the projected rows on demand.
Both spaces keep the same trajectory numbers, position offsets and gaps.
There is no second stored sequence of macrostate IDs.

## HDF5 layout

The [schema reference](H5MTB.md) specifies types, versions, checks and
optional groups. The minimum file contains a network or a trajectory
collection. Root attributes identify the format and schema version.

```text
/
├── network/
│   ├── nodes/
│   │   ├── ids
│   │   ├── weights
│   │   └── labels/             # Optional sparse ID-to-string table
│   ├── edges/
│   │   ├── offsets
│   │   ├── targets
│   │   └── weights
│   └── indexes/                # Public lookup and optional reverse adjacency
├── trajectories/
│   ├── states
│   ├── offsets
│   └── labels/                 # Optional ID-to-string dictionary
├── mappings/
│   └── state_to_node/          # Optional tracked source catalogue and assignment
├── metadata/                   # Optional provenance
└── analyses/                   # Reserved for versioned analysis results
```

### Network snapshot

- Keep public IDs in `original_ids` order. Use signed 64-bit IDs, unsigned
  64-bit node weights and the [storage mode](TRANSITION_NETWORK.md#storage-modes)
  widths for target rows and edge counts. Use unsigned 64-bit offsets so
  the terminal offset can equal $2^{32}$ even with 32-bit target rows.
- Preserve exact Unicode labels, zero-weight nodes and edges, isolated
  nodes and self-loops. Node weights include independent `add_visit` counts.
  Restore them once, separately from edges. Replaying edges through
  `add_transition` would count their source visits twice.
- Store `dt` as a magnitude with either a physical time unit or an explicit
  reduced-unit designation. Record `storage`, `n_frames`, `n_trajectories`,
  `n_visits`, `n_transitions` and the last public ID for continuation.
  Represent a missing endpoint explicitly, including after a trailing gap
  or removal of the last state. ID zero is valid.
- Derive probabilities from counts. Rebuild mutable Rust lookup tables
  and adjacency lists on load. Keep the RAM incoming index lazy. An
  optional on-disk reverse index serves a separate query workload.

Transfer node and edge arrays in bounded blocks in both directions.
On save, iterate the existing outgoing lists in source order and emit
offsets from a running edge count. Split even a single very large row
across buffers. On load, reserve validated capacities and build the Rust
graph directly. Bound scratch space independently of edge count, including
when creating lookup indexes by sorting runs and merging them from disk.
Keep the source stable throughout a save. An interrupted transfer must
leave both the source and any previous destination usable.

### Partial access by node

Use compressed sparse row (CSR) layout for outgoing edges on disk.
For $N$ nodes and $E$ directed edges, `offsets` contains $N+1$ nondecreasing
entries, starting at zero and ending at $E$. Both `targets` and edge
`weights` have length $E$. Each target is a row in `nodes/ids`. An empty
row has equal consecutive offsets.

For a known row `r`, read `nodes/weights[r]` for the weight. For outgoing
edges, read `start, stop = edges/offsets[r:r+2]`, then the matching
`[start:stop]` slices of targets and counts. Translate target rows back
to public IDs for the Python interface. Preserve outgoing order within
each row. Reading one weight or neighborhood must leave trajectories untouched.

Public IDs can be sparse or appear out of order. Use direct addressing
when IDs equal rows. Otherwise store sorted keys and parallel row numbers
for ID and label lookup. Load a small directory of first keys every 1,024
entries on first access. Resolve a key by searching the directory, then
one page. Never allocate an array sized by the largest public ID.

An optional incoming index can group source rows and references to outgoing
edge positions by target. This keeps one authoritative count per edge.
Without the index, finding all incoming edges can require scanning all $E$
edges. For full sweeps such as SSD candidate selection, read consecutive
blocks of edges and reuse node
weights when they fit in RAM.

### Read-only view

`TransitionNetwork.open` returns a context-managed `TransitionNetworkView`.
It owns the file handle, exposes no graph mutators and closes idempotently.
Queries and iterators using a closed view raise `ValueError`. Values already
returned and networks materialized by `view.load()` remain independent.

| Query | Contract |
| --- | --- |
| `node_weight`, `edge_weight`, `out_edges`, `heaviest_out_edge`, `out_neighbors_by_weight` | Match the in-memory ID and label semantics, loop policy and tie breaking. Missing nodes raise `KeyError`. |
| `get_node_weights(nodes=None)` | Resolve keys in batches, combine reads within each touched chunk and restore caller order and duplicates in a `uint64` array. |
| `get_edge_weights(sources, targets)` | Read each distinct requested source row once per batch and preserve pair order and duplicates. |
| `get_node_probabilities`, `get_transition_probabilities` | Return aligned `float64` arrays. An undefined distribution gives NaN. |
| `iter_node_blocks()`, `iter_edge_blocks()` | Yield NumPy columns with public `int64` IDs and `uint64` counts. |
| `iter_nodes()`, `iter_edges()` | Yield public `(id, weight)` and `(source, target, weight)` records in row and CSR order. Use bounded transfers underneath. |
| `in_edges(node, allow_scan=False)` | Use the incoming index when present. When absent, explain the cost and require `allow_scan=True` for a streaming scan. |
| `source_id`, `node_for_microstate`, `project_states` | Use the stored map. Report unavailable tracking explicitly when absent. |
| `microstates_of_node(node, allow_scan=False)` | Return sorted source IDs. Use the identity map directly or choose an explicit scan or cache for a frozen map. |

For a single reverse lookup on a frozen catalogue, use
`allow_scan=True` to stream the assignment table. For repeated queries,
call `view.build_microstate_index()`. It loads both mapping columns
and sorts them by target, requiring 16 bytes per source in the resulting
cache plus temporary sorting space. Inspect `view.has_microstate_index`
or free the arrays with `view.drop_microstate_index()`. Closing the view
releases its cache. The on-disk 1.0 schema stays unchanged.

Outgoing queries check the full requested CSR row before returning a
weight or ranking, even when the target appears near the start. These
checks cover row bounds, duplicate targets and counts exceeding source
visits. A row spanning multiple buffers can use up to 1 MiB of target
flags or temporary SQLite space in larger networks. Iteration checks
successive blocks as it reads them. Use full validation to certify the
whole file, including unrelated rows, indexes and declared totals.

Use `cache_mib=1` to set a 1 MiB HDF5 cache per dataset. Use
`cache_ids=True` to preload the complete ID vector at a cost of eight
bytes per node. Both options are keywords on `TransitionNetwork.open`.
The view exposes counts, `dt`, storage mode, index availability and label lookup
without scanning edge arrays. Keep the view's directory and chunk caches
bounded. Page large directories if they exceed the cache budget. Full
validation is a separate operation.

## Streaming trajectory input

Store trajectories as one sequence of integer state IDs with a separate
array of trajectory offsets. A collection of $T$ trajectories needs $T+1$
offsets. Offsets count positions including gaps. An integer `-1` breaks
continuity within a trajectory and contributes no valid frame. Encode
repeated labels once in the trajectory dictionary. The strings `"1"` and
`"-1"` remain labels.

The reader supports `h5mtb`, numeric NumPy arrays
(`.npy`) and text columns (`.txt`, `.csv`, `.tsv`). These adapters import
discrete observations. Graph persistence uses the single HDF5 schema.

```python
from metabasis import TransitionNetwork

net = TransitionNetwork.from_trajectory_file(
    ["run-1.txt", "run-2.txt"], state_type="label", dt="2 ps"
)
numeric = TransitionNetwork.from_trajectory_file("states.npy", storage="compact")
```

- For UTF-8 text, default to `state_type="id"`. In `"label"` mode preserve
  numeric-looking labels and spaces exactly. Each line in `.txt` or record
  in CSV/TSV supplies one observation. Use standard quoting for delimited
  records. Select a zero-based column (default 0), or a name with
  `header=True`. Reject malformed records with path and record number.
  Reject blank values unless explicitly chosen as `gap_token`. Numeric
  `-1` always means gap. In label mode it is a label unless selected as
  the gap token. Reject ambiguous column names and conflicting gap rules.
- Memory-map integer `.npy` files without pickle. Treat a vector as one
  trajectory and each matrix row as an independent run. Reject object
  arrays. For `.h5mtb`, follow the stored trajectory offsets. Stream the
  offsets too, carrying the last boundary into the next buffer.
- Treat separate files and independent rows as trajectory boundaries.
  Preserve the predecessor across I/O blocks within a trajectory. Never
  bridge a gap, repeat the boundary frame or count a block as a new run.
- Use the recorded `dt` where available. Require equivalent physical
  intervals across inputs after unit conversion. Reject conflicting
  overrides and mixing physical and reduced time. When unspecified for
  every input, use the constructor default of one reduced unit.
- Apply the [label assignment rules](TRANSITION_NETWORK.md#unique-node-labels)
  across a logical batch. For mixed input, reserve all explicit IDs before
  assigning labels, using a stored dictionary or a preliminary pass. A later
  numeric ID must not collide with an earlier automatically assigned ID.
- Bound temporary frame buffers independently of the trajectory length.
  The graph and label dictionary can grow with the number of distinct states
  and transitions. Feed blocks to the existing Rust counter. Each iterator
  block carries the zero-based trajectory index, position within it, state
  IDs and an end-of-trajectory flag. Allow the same block stream to feed the
  archive writer without retaining all observations.

### State identity across files

Treat an ordered list of files as one logical batch. Preserve each file's
trajectory boundaries and its distinction between explicit and generated
IDs. A single native archive replay preserves its recorded bindings.

1. Reserve the union of explicit numeric IDs. An explicitly bound label
   has one ID and an ID has at most one bound label. Reject incompatible
   bindings, identifying both sources. Numeric IDs are shared by caller
   convention. Mixing unrelated numeric discretizations requires an
   explicit remapping before import.
2. Reconcile generated IDs by exact label. Prefer an explicit binding for
   that label. Otherwise assign the lowest free ID in first-observation
   order across the batch. Translate each file's local codes before
   counting. Build a common dictionary once per import.
3. Require a preliminary pass or a supplied dictionary when a later
   explicit ID could conflict with an earlier generated one. A non-seekable
   mixed input without such a dictionary must fail before publishing data.

For example, independent label files `["a", "b"]` and `["b", "a"]` can
both encode `[0, 1]` locally. Together they must yield one transition in
each direction. If a third file supplies explicit ID 0, the two generated
IDs become 1 and 2. A block boundary must never alter this result.

### Archiving a block stream

```python
import metabasis as mtb

blocks = mtb.io.iter_trajectory_blocks("experiment.h5mtb", block_size=1024)
mtb.io.save_trajectories("observations.h5mtb", blocks, compression="gzip")
for block in mtb.io.iter_trajectory_blocks("experiment.h5mtb", space="network"):
    print(block.trajectory_index, block.position, block.states, block.end_of_trajectory)
```

Each `TrajectoryBlock` contains a one-dimensional integer array and the
sampling interval. Original-space blocks from a collection share the
`labels` dictionary and the `generated` set, which can grow as the iterator
discovers names. Projected blocks contain current numeric IDs. Stream
blocks in order from the start of the collection through a complete run.

An integer NumPy array goes straight to the HDF5 writer. For ragged or
one-shot inputs the writer spools integer codes and boundaries beside the
destination. Budget eight temporary bytes per observation and per boundary
in addition to the finished file. Sparse indexes, label sorting, incoming
edges and full validation can use temporary SQLite tables. Full validation
uses the system temporary directory. In memory, the graph, dictionaries
and sets of reserved IDs can grow with the number of distinct states.

## Disk benchmarks and defaults

The [disk benchmark suite](../benchmarks/h5mtb/README.md) compares six
storage options on an ext4 SSD. The selected defaults balance random
queries, full reads and file size. Keep the choices per dataset so a
single file can serve both local graph queries and sequential replay.

| Dataset or operation | Initial default | Reason |
| --- | --- | --- |
| Graph and lookup arrays | Byte shuffle, Zstandard level 1, 4,096 elements per chunk | Small random reads and faster writes than level 3 at a size cost below 2% on both graphs. |
| Trajectory arrays | Byte shuffle, Zstandard level 3, 65,536 elements per chunk | Substantial space savings over level 1 and bounded memory during counting. |
| Arrays smaller than 4 KiB | Contiguous, uncompressed | Avoid filter overhead and the observed Blosc2 failure with an 88-byte table. |
| Trajectory reader | Up to 262,144 observations per transfer | Batch short rows and carry the predecessor across long-row blocks. |
| Read-only view | 1 MiB chunk cache per active dataset, configurable | Bound memory for multiple open arrays. Consider 4 MiB for repeated queries. |

Use `compression="gzip"` for gzip level 1 with byte shuffle, `"lzf"`
for LZF, `"blosc2-lz4"` for Blosc2 with LZ4, `"zstd"` for Zstandard
or `None` for uncompressed storage. Use Zstandard by default when available. If the
automatic writer cannot encode it, use gzip and report the selection.
An explicitly requested filter must be available. On read, diagnose
missing [filter plugins](https://hdf5plugin.readthedocs.io/en/stable/usage.html)
for the requested datasets. Opening a network should not require the
filters for an unused trajectory collection. Keep Blosc2 with LZ4 as a
speed-oriented option pending compatibility checks across installations.

### Public API measurements

The initial [end-to-end suite](../benchmarks/h5mtb/README.md#public-api) measured
the complete transfer between the Rust graph and disk. On the one-million
node grid with five million directed edges, the median save took 392 ms
and loading a mutable graph took 635 ms. Full validation took 1.51 s.
Opening a view and returning one outgoing row read 192 KiB from storage
both with and without ten million archived positions.

Enabling tracking did not change the measured construction RSS on a
separate million-node graph. The first grouping used 30.89 MiB of
additional sampled RSS with tracking and 7.63 MiB without it, including
the temporary edit mapping in both cases. Subsequent edits reuse the
frozen source catalogue.

After consolidation the [paired measurements](../benchmarks/h5mtb/README.md#consolidation-results)
showed the median sparse snapshot write falling from 5.17 to 2.56 s.
The writer appends index records and uses bounded runs to emit aligned
columns together in ID order and label order. The checked read of the
66,001-edge row took 17.99 ms compared with 14.09 ms originally.

The following prototype measurements isolate layout and filter costs.

### Graph queries and sweeps

The [grid comparison](../benchmarks/h5mtb/results/levels-grid.csv) used
one million nodes and five million edges. The contiguous baseline took
80.11 MiB. With Zstandard level 1 the following medians show how chunk
size affects the same graph. Random timings exclude opening the file and
include assembling a Python dictionary of outgoing edges.

| Elements | MiB | Full array read (ms) | Cold outgoing (ms) | Repeated outgoing (µs) |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 10.09 | 298 | 1.60 | 36 |
| 4,096 | 6.81 | 195 | 1.60 | 178 |
| 65,536 | 4.69 | 147 | 2.61 | 1,520 |

At 4,096 elements, an uncached weight query took 0.45 ms. Opening the
view cost about 1.2 ms separately. A sequential sweep checking target
ranges and summing edge counts used 6.54 MiB of additional sampled RSS,
compared with 81.80 MiB for reading all arrays. Graph transfer timings
exclude conversion between CSR and the mutable Rust graph.

With [250,000 sparse IDs](../benchmarks/h5mtb/results/levels-sparse.csv),
the median cold weight query took 1.81 ms by ID and 2.22 ms by label.
Returning a low-degree neighborhood took 3.09 ms. For repeated queries
of 8,192-target hubs, caching the 1.91 MiB ID vector lowered the median
time from 9.54 to 1.50 ms per row, excluding the preload. Make this cache
optional for repeated high-degree lookups.

The [combined file experiment](../benchmarks/h5mtb/results/view.csv)
added ten million observations to the grid file. File size grew from
6.81 to 10.62 MiB. One cold outgoing query including opening read 84 KiB
from storage for the graph alone and 88 KiB with trajectories. Increasing
the HDF5 cache from 1 to 4 MiB per dataset reduced a repeated 128-row
pass from 176 to 34 µs per query in the combined file.

### Trajectory replay

The [long runs](../benchmarks/h5mtb/results/stays.csv) took 3.81 MiB
instead of 38.15 MiB for contiguous arrays. Counting all ten million
positions from disk took 223 ms with a sampled RSS increase of 5.95 MiB.
For [100,000 short runs](../benchmarks/h5mtb/results/short.csv), the
same number of positions occupied 8.06 MiB and took 450 ms to count.
Every streamed result matched the constructor on the same observations.
The inputs differ in both boundary frequency and self-transition rate.

### Earlier in-memory exploration

Choose lossless compression and chunk sizes per dataset. Small chunks favor
random node queries. Larger chunks can suit sequential trajectory reads.
HDF5 reads a whole compressed chunk to serve even one element and can cache
it for later queries. See [chunked storage](https://docs.h5py.org/en/stable/high/dataset.html#chunked-storage)
and the [chunk cache](https://docs.h5py.org/en/stable/high/file.html#chunk-cache).

An exploratory in-memory HDF5 test used one million nodes, five million
edges, public IDs equal to rows and a 1 MiB cache per dataset. The times
are medians of three runs of 400 random queries through an open `h5py`
handle. The outgoing query reads offsets, target rows and counts.

| Filter | Elements per chunk | File size (MiB) | Weight (µs) | Outgoing row (µs) |
| --- | ---: | ---: | ---: | ---: |
| Uncompressed, contiguous | — | 80.11 | 40 | 134 |
| Zstandard level 3 + shuffle | 1,024 | 10.40 | 53 | 171 |
| Zstandard level 3 + shuffle | 4,096 | 6.77 | 73 | 262 |
| Zstandard level 3 + shuffle | 65,536 | 4.72 | 428 | 1,703 |
| Blosc2 + LZ4 + shuffle | 4,096 | 13.55 | 53 | 195 |
| Blosc2 + Zstandard + shuffle | 4,096 | 7.53 | 62 | 249 |
| Gzip level 1 + shuffle | 4,096 | 7.67 | 111 | 367 |

These synthetic measurements exclude physical disk latency, file opening,
label lookup and construction of Python result dictionaries. The disk
experiments above include these costs where indicated.

## Delivery and acceptance tests

| Order | Deliverable | Required checks |
| --- | --- | --- |
| 1 | Source tracking | Compare successive merges and removals against direct projection of the original observations. Test fresh IDs, aliases, ID reuse, empty graphs, rollback on overflow and independent copies in all three modes. Measure tracking disabled and enabled. |
| 2 | Snapshot writer, loader and validator | Round-trip all modes, sparse IDs, zero counts, explicit visits, units, endpoints, frozen and growing catalogues. Continue after load. Reject malformed arrays, conflicting labels, incompatible versions, unavailable filters and unsafe narrowing. |
| 3 | Atomic publication | Inject failures during writing, validation and publication. Verify the previous file byte for byte. Test a competing destination creation and explicit replacement of an archive. |
| 4 | File ingestion and optional archives | Compare single-position and large blocks to the constructor, including gaps, unequal runs, late explicit IDs, label collisions, long Unicode and embedded zero bytes. Test all three relationships and independent replay after edits. |
| 5 | Read-only views | Check queries against the loaded graph, including negative lookups, repeated batch IDs, closed handles, high-degree rows and reverse indexes. Verify bytes read for a single row in a combined file. |
| 6 | End-to-end benchmarks | Repeat the disk suite through the public API, including CSR conversion, validation, indexed Unicode keys, checksum overhead, peak RAM, storage conversion and a single source row larger than a transfer buffer. |

The [snapshot tests](../tests/test_h5mtb.py) cover empty rows, rows larger
than one transfer, failures during publication and malformed data. The
[trajectory tests](../tests/test_trajectory_io.py) include offset blocks
with more than 65,536 independent runs, dictionary reconciliation and
gap handling. The [tracking tests](../tests/test_microstates.py) compare
successive edits with recounting the original projected observations.
