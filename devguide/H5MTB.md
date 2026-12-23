# h5mtb 1.0 schema

This document specifies the storage contract for the [public file API](IO.md).
Prototype benchmark files tagged
`h5mtb-benchmark` are fixtures and must fail the format check.

## Container and versions

A file contains one network snapshot, one collection of discrete
trajectories, or both. Use ordinary HDF5 groups, attributes and arrays.
Keep all required data inside the file. No pickled objects, executable
metadata, external datasets or links are needed.

| Root attribute | Type | Meaning |
| --- | --- | --- |
| `format` | UTF-8 | Exactly `h5mtb` |
| `version_major`, `version_minor` | `u16` | Initially 1 and 0, independent of the Metabasis release |
| `relation` | UTF-8 | Required only when both data groups exist. One of `independent`, `identity`, `mapped`. |
| `required_features` | UTF-8 | Comma-separated feature names. Absent or empty for 1.0. |

Reject unknown major versions and required features before interpreting
data. Within a major version, minor revisions may add optional data.
Readers may ignore unknown optional groups. Changing the interpretation
of existing counts, IDs or units requires a new major version.
`/metadata` may record the writer version, creation time and provenance.
Reserve `/analyses` for future results with their own versions and explicit
references to the relevant states. Neither group participates in counting.

All arrays below are one-dimensional. Numeric types have explicit bit
widths, written little-endian. A public ID is in `[0, 2**63 - 1]`. A
**row** is a zero-based position local to a specific table. Use unsigned
64-bit offsets, including the final one-past-the-end value, even for
32-bit rows. All offset vectors start at zero, are nondecreasing and end
at the length of their respective payload. An empty table has offsets
`[0]`. Missing optional data and an empty required array are distinct.

Both `/network` and `/trajectories` carry a finite positive `dt_value`
and `dt_unit` as attributes. Use a numeric scalar with checked conversion
and either `reduced` or a PyUnitWizard time unit. Reject invalid dimensions
and silent numeric narrowing. Linked groups must have the same physical
interval or the same reduced interval. An independent collection can have
a different interval.

## Network

Let $N$ be the number of nodes and $E$ the number of distinct directed
edges. The `storage` attribute determines the row type `I` and the edge
count type `W` using the [storage modes](TRANSITION_NETWORK.md#storage-modes).
For `compact` use `u32/u32`, for `standard` use `u32/u64`, and for
`large` use `u64/u64`.

| Dataset under `/network` | Type | Length | Meaning |
| --- | --- | ---: | --- |
| `nodes/ids` | `i64` | $N$ | Unique public IDs in `original_ids` order |
| `nodes/weights` | `u64` | $N$ | Source visits plus explicit visits |
| `edges/offsets` | `u64` | $N+1$ | Row boundaries for outgoing edges |
| `edges/targets` | `I` | $E$ | Destination rows in `nodes/ids` |
| `edges/weights` | `W` | $E$ | Counts aligned with targets |

Store `n_frames`, `n_trajectories`, `n_visits` and `n_transitions` as
`u64` attributes. Infer $N$ and $E$ from array lengths. The `last_id`
attribute is an `i64` public ID, or `-1` for no continuation endpoint.
A valid endpoint can have zero weight. A trailing gap or removal of the
endpoint clears it. Historical frame and trajectory counters survive
removal, including removal of the entire network.

Each source row contains at most one record per target. Keep self-loops
and zero-weight records. Equal adjacent offsets mean no outgoing edges.
Preserve the order of destinations within a row. CSR traversal groups
edges by source, so global insertion order and incoming enumeration order
are outside the persistence guarantee. Numeric rankings retain their
public-ID tie breaks.

### Lookup indexes

Set `id_lookup` to `direct` when every ID equals its row, otherwise
`sorted`. The latter requires `indexes/id`. Labeled nodes require
`indexes/label`. Keep the following arrays inside each sorted index.

- `keys` and `rows` give sorted unique public IDs and their node rows,
  or sorted UTF-8 label keys and their node rows. Compare labels by exact
  bytes. Use the string layout below for variable-length keys.
- `directory` contains the first key of every 1,024 entries. The directory
  can itself be paged. A lookup outside the key range or between keys
  reports an unknown node. Check the resolved node against the key.

The optional `indexes/incoming` contains `offsets` of length $N+1$,
`sources` and `edge_positions` of length $E$. Both reference arrays use
`I`. Each position appears exactly once, belongs to its declared source
row and points to the destination whose incoming row contains it. Read
weights from the outgoing records. RAM loading can ignore these indexes
and rebuild its own structures.

## Labels

Use a sparse label table wherever labels are present. During import encode
the original Unicode text as UTF-8, preserving case, whitespace and embedded
zero bytes. Reject blank or duplicate labels and invalid UTF-8. Do not
truncate, trim, case-fold or normalize Unicode.

| Path within a label group | Type | Meaning |
| --- | --- | --- |
| `ids` | `i64` | One owner public ID per label, sorted by owner ID |
| `offsets` | `u64` | Byte boundaries, one more entry than labels |
| `bytes` | `u8` | Concatenated UTF-8 payload |
| `generated` | `u8` | Trajectory dictionaries only. One flag per owner, 1 for a file-local ID assigned from a label and 0 for an explicit binding. |

Use `/network/nodes/labels` for current labels, `/trajectories/labels` for
the archived state dictionary and `/mappings/state_to_node/labels` for
the frozen source catalogue. Owner IDs refer to the respective namespace.
For a sorted string index, store just `offsets` and `bytes` under `keys`
or `directory`. Implementations can build sorted indexes in bounded runs.
The fixed-width labels used in the benchmark do not constrain these tables.

## Trajectories

| Dataset under `/trajectories` | Type | Meaning |
| --- | --- | --- |
| `states` | `i32` or `i64` | Original state IDs and the gap marker `-1` |
| `offsets` | `u64` | Boundaries between independent trajectories, measured in positions |

Use `i32` only when all IDs fit, otherwise use `i64`. For a single pass
with unknown range, start with `i64`. Preserve gaps and repeated states.
A run must have at least one position. Runs containing only gaps may
occur inside a collection. A position containing a gap contributes to
the offset count and contributes zero valid frames. Retain every run
boundary, including between equal neighboring states.

Every generated ID has a dictionary entry. Unlabeled numeric IDs are
explicit. A numeric observation explicitly bound to a label also reserves
that ID. Restore the recorded bindings on single-file replay. For multiple
files follow the [reconciliation rules](IO.md#state-identity-across-files).
A file's stored state IDs never refer to the row numbers of a CSR snapshot.

## Optional source mapping

Presence of `/mappings/state_to_node` indicates that the graph tracks
microstates. This group requires `/network` and can survive without archived
trajectories. Store the `frozen` flag as a `u8` attribute so that resuming
construction agrees with [the live graph](IO.md#mapping-contract).

| Dataset | Type | Meaning |
| --- | --- | --- |
| `state_ids` | `i64` | Unique original public IDs in increasing order |
| `node_ids` | `i64` | Corresponding current public ID or `-1` for removal |

Keep both arrays aligned, including when empty. Repeated target IDs are
expected after grouping. Every live target must be present in the network.
The source catalogue retains removed entries and original labels. Use
binary search on `state_ids` for numeric lookups. When source labels
exist, include an `indexes/label` table inside `state_to_node` using
the same lookup rules and `u64` positions in the source catalogue. An
unfrozen map is the identity over the current catalogue. A frozen map may
omit later additions to the graph. Persist the mapping explicitly even
when it is implicit in RAM.

With `relation="mapped"`, encode linked observations in the source
catalogue's IDs. Resolve labels against that catalogue at write time.
With `relation="identity"`, use the current graph's public IDs. For both,
reject unknown observations and conflicting explicit bindings. Store the
dictionary needed to replay the trajectories independently. Project each
observation at most once. A projected removal and an input gap both yield
`-1`, while the archived sequence retains the distinction.

## Validation contract

`mtb.io.validate(path, level="basic", scope="all")` returns a
report on success and raises a diagnostic on invalid data. Include the
path, group, dataset and failing row or position when available. Support
`scope="network"` and `scope="trajectories"` to check each independently.

- **Basic** checks the header, requested groups, required features,
  attributes, dimensions, dtypes, parallel lengths, offset endpoints and
  available decoding filters for the requested data. It has no full scan.
  Check bounds before allocating or indexing native buffers.
- **Full** also streams all selected datasets and checks offset ordering,
  key uniqueness, labels, target bounds, per-source uniqueness, lookup
  directories and reverse indexes. Verify valid endpoint membership, map
  coverage and the declared relationship when both groups are selected.
  Check sums using widened or checked arithmetic before narrowing.
  Validate all row counts against
  $w_i \geq \sum_j w_{i\to j}$, and independently verify
  $\sum_i w_i = n_{\rm visits}$ and
  $\sum_{ij} w_{i\to j} = n_{\rm transitions}$.
  Historical counts and projected replay totals can differ after edits.

Opening a view uses basic checks and validates each accessed slice before
exposing it. Loading validates all authoritative graph data during transfer,
including the mapping, without requiring trajectory access. Invalid inputs
must never publish a partial graph. Full cross-file or cross-group checks
are explicit. Use bounded validation passes and temporary sorted runs when
large indexes exceed the memory budget.
