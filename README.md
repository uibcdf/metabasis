# Metabasis

[![MolSysSuite: Scientific Component](https://img.shields.io/badge/MolSysSuite-scientific%20component-0b7285?labelColor=24292f)](https://github.com/uibcdf/molsyssuite/blob/main/devguide/repository_badges.md#scientific-component)

**Metabasis** (*μετάβασις*, Greek for *transition*) is a Python/Rust library
for **graph-first transition networks** built from stochastic trajectories to
uncover metastable basins, kinetic hierarchies, free-energy disconnectivity,
coordinate-dependent diffusion, memory effects, and transition pathways on
free-energy landscapes.

## Build and grow a transition network

Each pair of consecutive microstates contributes one visit to its source and
one count to the directed edge, including self-loops. The last frame of a
segment has no successor and contributes no automatic visit.

In the MolI development environment with Rust and the build dependencies installed,
build the optimized extension and run the tests with

```bash
conda activate MolI_dev@3.14
python -m pip install -e . --no-build-isolation --no-deps
python -m pytest
cargo test --manifest-path rust/Cargo.toml --locked
```

```python
from metabasis import TransitionNetwork

net = TransitionNetwork([[10, 10, 30], [30, 10]], dt="2 ps")
assert net.node_weights == {10: 2, 30: 1}
assert net.n_frames == 5
assert net.n_visits == net.n_transitions == 3
assert net.edge_weights == {(10, 10): 1, (10, 30): 1, (30, 10): 1}

net.add_trajectories([20, 30])  # Independent run, no edge from 10 to 20
net.extend_trajectory([30, 10])  # Same run, includes the boundary hop 30 -> 30
assert net.edge_weight(30, 30) == 1
assert net.out_edges(30) == {10: 2, 30: 1}
assert net.transition_probabilities[30, 10] == 2 / 3

# Build from aggregate counts without supplying a trajectory.
counts = TransitionNetwork(dt="2 ps")
counts.add_transition(10, 30, weight=3)
counts.add_visit(10)
assert counts.node_weights == {10: 4, 30: 0}
assert counts.transition_probabilities == {(10, 30): 1.0}
```

Inputs may be a single sequence, a list of trajectories of different lengths,
or a 2D array with one trajectory per row. Use consistent microstate IDs or
labels and a common sampling interval `dt` (default 1 in reduced units). A `-1` gap
breaks continuity, including across blocks. Each block must contain only new frames.
The network keeps the last state for continuation and discards trajectory history.
For numeric data, pass the NumPy array directly. Rust reads matrices in
blocks and preserves row boundaries. Aligned native `int32`, `uint32` and
`int64` inputs avoid a full-size conversion buffer.
See the [construction rules](devguide/TRANSITION_NETWORK.md) for the difference
between overlapping independent fragments and consecutive blocks.

Use `node_weight(i)`, `edge_weight(i, j)`, `in_edges(i)` and `out_edges(i)` for
local queries. The first `in_edges(i)` builds an optional incoming index.
Release it with `drop_incoming_index()`. The plural weight and probability
properties return full dictionary snapshots.

### Query large networks

Request matching pairs in one call or traverse the graph in NumPy blocks.
Each returned array is independent of future graph edits. The same queries
are available through a read-only file view.

```python
from metabasis import TransitionNetwork

net = TransitionNetwork([10, 20, 10, 30])
assert net.get_node_weights([20, 10, 20]).tolist() == [1, 2, 1]
assert net.get_edge_weights([10, 10], [20, 10]).tolist() == [1, 0]
assert net.get_transition_probabilities([10, 10], [20, 30]).tolist() == [0.5, 0.5]

total = sum(int(counts.sum()) for _, _, counts in net.iter_edge_blocks())
assert total == net.n_transitions
```

Use `iter_nodes()` and `iter_edges()` for individual records. The
[query guide](devguide/TRANSITION_NETWORK.md#bulk-queries-and-iteration) covers
ordering, validation, undefined probabilities and memory costs.

### Choose a storage mode

The default `storage="standard"` uses 32-bit internal references and 64-bit
edge counts. Use `"compact"` for 32-bit edge counts or `"large"` for 64-bit
references and counts. All modes keep 64-bit node weights and totals.

```python
from metabasis import TransitionNetwork

net = TransitionNetwork([0, 1, 1, 2], storage="compact")
wide = net.to_storage("standard")
assert net.storage == "compact" and wide.storage == "standard"
assert wide.edge_weights == net.edge_weights
```

Conversion produces an independent network. A compact edge can hold
4,294,967,295 transitions. Widen before merging nodes if the combined
count could exceed that limit. See the
[storage rules](devguide/TRANSITION_NETWORK.md#storage-modes) for examples.

## Refer to a node by name

Each distinct string in a trajectory becomes a unique node label. A new
network built from strings assigns integer IDs starting at zero in order
of first appearance. The same label always refers to the same node across
trajectories, as long as the label is registered.

```python
from metabasis import TransitionNetwork

net = TransitionNetwork(["a", "b", "b", "d"])
assert net.labels == {0: "a", 1: "b", 2: "d"}
assert net.node_weights == {0: 1, 1: 2, 2: 0}
assert net.edge_weight("b", "b") == 1
net.extend_trajectory(["a"])
assert net.edge_weight("d", "a") == 1
```

You can also assign labels explicitly and mix labels and integer IDs in
node operations. Returned IDs remain numeric.

```python
from metabasis import TransitionNetwork

net = TransitionNetwork([42, 73, 42])
net.set_label(42, "A")
net.set_label(73, "B")
net.add_transition("A", 73)
assert net.edge_weight("A", "B") == 2
assert net.get_id("A") == 42
assert net.get_label(73) == "B"
assert net.heaviest_node(["A", "B"]) == 42
```

Only trajectory input registers new labels automatically. An unknown label
in a manual update or query raises `KeyError`. See the [label rules](devguide/TRANSITION_NETWORK.md#unique-node-labels)
for renaming, grouping and storage costs.

## Group, edit and rank states

```python
from metabasis import TransitionNetwork

net = TransitionNetwork([0, 1, 2, 2, 3, 2, 1, 2])
groups = [[0, 1], [2, 3]]
coarse = net.group_nodes(groups, new_ids=[10, 20], in_place=False)
assert net.n_nodes == 4
assert coarse.node_weights == {10: 3, 20: 4}
assert coarse.ascent_candidates().tolist() == [20, 20]

edited = net.group_nodes([0, 1], new_id=0, in_place=False)
assert edited.heaviest_node([0, 3]) == 0
assert edited.nodes_by_weight() == [0, 2, 3]
assert edited.heaviest_out_edge(0) == (2, 2)  # Target ID and edge count
assert edited.out_neighbors_by_weight(0) == [2, 0]
edited.remove_nodes([2])
assert edited.node_weights == {0: 1, 3: 0}

net.group_nodes(groups, new_ids=[10, 20])
assert net.edge_weights == coarse.edge_weights
```

Grouping accumulates both ends of each transition, including self-loops.
Pass one group with an optional `new_id` or several disjoint groups with
optional `new_ids`. By default, `group_nodes` updates the network in place
and returns `None`. Set `in_place=False` to return an independent network.
Removing a node deletes incident edges and deducts their counts from surviving
sources. See the [editing rules](devguide/TRANSITION_NETWORK.md#editing-and-copying-the-graph)
for continuation and independent visits.

## Save, inspect and replay a network

Install the optional HDF5 dependencies with `python -m pip install '.[io]'`.
A snapshot stores the current graph, labels, sampling interval and continuation
state. Supply the original observations separately to archive them in the
same file. Use `track_microstates=True` at construction to preserve the
original state assignments through grouping and removal.

```python
import metabasis as mtb

rows = [["a", "b", "b"], ["c", "a"]]
net = mtb.TransitionNetwork(rows, dt="2 ps", track_microstates=True)
net.group_nodes(["a", "b"], new_id="a")
net.save("walk.h5mtb", trajectories=rows, relation="mapped")

with mtb.TransitionNetwork.open("walk.h5mtb") as view:
    assert view.node_weight("a") == 2
    assert view.out_edges("c") == {view.get_id("a"): 1}
    assert view.node_for_microstate("b") == view.get_id("a")

current = mtb.TransitionNetwork.load("walk.h5mtb")
original = mtb.TransitionNetwork.from_trajectory_file("walk.h5mtb")
assert (current.n_nodes, original.n_nodes) == (2, 3)
assert current.microstates_of_node("a").tolist() == [0, 1]
assert current.source_id("b") == 1
current.drop_microstate_index()
assert mtb.io.validate("walk.h5mtb", level="full")["valid"]
```

Use `net.save(path)` for the graph alone and `mtb.io.save_trajectories(path, rows)`
for observations alone. By default both writers refuse to replace an existing
file. Passing `overwrite=True` replaces the entire file. The default compression
is Zstandard when available, with a warning and gzip fallback otherwise.
Choose `compression="gzip"` for exchange without external filter plugins.

`from_trajectory_file` also accepts integer NumPy files and UTF-8 text files.
For example, use `state_type="label"` with a list of CSV paths to count
independent runs containing names. The [I/O guide](devguide/IO.md) covers
column selection, gap tokens, streaming and projection after graph edits.

## Design goals

1. **The weighted directed graph is the primary mathematical object.**
   `TransitionNetwork` stores visit and transition counts in a sparse
   graph in Rust. Normalizing the counts gives the empirical probabilities
   used by Prada-Gracia et al. (2009). Sparse matrix views are planned for
   spectral and linear-system solvers.
2. **Markovianity is a testable regime, not an untested assumption** —
   topological basin discovery and free-energy disconnectivity rely on detailed
   balance rather than Markovianity, while dynamical propagation is explicitly
   qualified for memory ($R_\tau$, Chapman–Kolmogorov $D_{\mathrm{KL}}$,
   implied timescales, Krivov diffusive-scaling tests) and extended to
   non-Markovian regimes (core sets / milestoning, Hidden Markov Models,
   higher-order transition tensors).
3. **Three graph-based landscape traditions under one roof**:
   - **CMN, SSD (classic + improved), and free-energy/temporal hierarchies**
     (Prada-Gracia et al., 2009),
   - **Min-cut disconnectivity graphs, cut-based free-energy profiles (cFEP),
     and position-dependent diffusion $D(x)$ / natural coordinates**
     (Wales; Krivov & Karplus; Rao & Caflisch),
   - **Reversible MSM, PCCA+, exact MFPT, TPT, continuous-time `RateNetwork`,
     HMM, core sets, and multi-ensemble dTRAM / TRAM**
     (Noé, Prinz, Chodera, Vanden-Eijnden, Wu),
   supported by generic numeric **TICA / VAMP** and clustering plus modern
   interactive **D3.js / web-widget** and publication **`matplotlib`**
   visualizations.
4. **Domain-agnostic engine** — Metabasis never imports `molsysmt` or parses
   molecular file formats. In **MolI / MolSysSuite**,
   [LandscapeMT](https://git.uibcdf.org/MolI/landscapemt) consumes Metabasis as
   its transition-network, kinetics, and multi-ensemble reweighting kernel, while
   Metabasis remains directly usable for statistical physics, stochastic
   processes, complex networks, and teaching.

## Primary scientific lineage

- Prada-Gracia D, Gómez-Gardeñes J, Echenique P, Falo F (2009).
  *Exploring the Free Energy Landscape: From Dynamics to Networks and Back.*
  **PLoS Computational Biology** 5(6): e1000415.
  [`doi:10.1371/journal.pcbi.1000415`](https://doi.org/10.1371/journal.pcbi.1000415)

## Development documentation

See [devguide/README.md](devguide/README.md) for the scientific plan,
initial architecture, objectives, and milestone roadmap.
