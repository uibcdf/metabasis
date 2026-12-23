# Metabasis initial architecture

## 1. Design principles

1. **Sparse directed weighted graph first**.
   `TransitionNetwork` stores raw node and edge counts in Rust with
   $O(|V|+|E|)$ graph storage. Normalized probabilities are derived on demand.
   Planned sparse matrix views will support spectral and linear-system solvers.
2. **Continuous-time sister graph (`RateNetwork`)**:
   A lightweight directed weighted graph storing transition rates $k_{u \to v}$
   (in physical $\text{time}^{-1}$ units via `PyUnitWizard` or reduced units)
   supports coarse-grained master equations (Prada-Gracia Eq. 6), continuous-
   time kinetics, and Kinetic Transition Network imports without complicating
   the discrete-time core.
3. **Molecule-agnostic numeric boundary**:
   Metabasis includes generic numeric projection (**TICA / VAMP**) and
   clustering (*regular grid*, *k-means*, *regular-space*, *density-peak*,
   *core sets*) on numeric arrays. `TransitionNetwork` accepts discrete
   trajectories of integer IDs, string labels or both. The Rust counter
   works on integer IDs. Molecular data and file formats stay with consumers.
4. **Lean Rust numerical kernel + ergonomic Python API**:
   Performance-critical graph algorithms (boundary-safe pair/triple counting,
   Tarjan SCC, reversible MLE, classic SSD, Hoshen–Kopelman
   percolation, Gomory–Hu / Dinic max-flow min-cut, cFEP / Krivov $Z_{C,\alpha}$
   sweeps, sparse propagation, TPT pathway peeling, and dTRAM/TRAM fixed-point
   solvers) live in Rust (`PyO3` `abi3-py311`, `setuptools-rust` with explicit
   `debug = false` per `MolI/MolI#108`, releasing the GIL via `py.detach`).
5. **Native MolSysSuite support-library contract**:
   - **`smonitor`**: structured errors and diagnostics (`MTB-E*` / `MTB-W*`)
     distinguishing invalid contracts from physical/statistical warnings
     (disconnected graphs, detailed-balance violations, high memory $R_\tau$,
     anomalous subdiffusive scaling, low edge counts).
   - **`argdigest`**: centralized registry-style argument validation
     (`DIGESTION_STYLE = "registry"`).
   - **`depdigest`**: explicit optional-dependency governance (`matplotlib`,
     `anywidget` / JS viz, `networkx`, `deeptime`, `scikit-learn`).
   - **`pyunitwizard`**: seamless support for both dimensionless lags/energies
     and physical units (`ps`, `ns`, `us`, `1/ns`, `kJ/mol`, `kcal/mol`, `K`).
   - **`ackredit`** (optional): automatic method-level citations (Prada-Gracia
     et al. 2009, Krivov & Karplus 2004/2006/2010, Park & Pande 2006, Prinz et
     al. 2011, Metzner et al. 2009, Wu et al. 2016).
6. **Decoupled modern visualization (`metabasis.viz`)**:
   Separates (a) pure-data JSON scene/graph/dendrogram/cFEP builders (zero UI
   dependency), (b) static publication plots (`matplotlib`), and (c) modern
   interactive web/Jupyter visualizations (**D3.js** / `anywidget` /
   Cytoscape.js / Plotly), designed to interoperate cleanly with `MolSysViewer`
   when `LandscapeMT` links network nodes to 3D molecular structures.

---

## 2. Proposed repository and package layout

```text
metabasis/
├── pyproject.toml                 # setuptools + setuptools-rust (debug = false)
├── README.md
├── AGENTS.md
├── devguide/
│   ├── README.md
│   ├── SCIENTIFIC_PLAN.md
│   ├── ARCHITECTURE.md
│   ├── TRANSITION_NETWORK.md
│   ├── IO.md
│   ├── H5MTB.md
│   └── ROADMAP.md
├── rust/
│   ├── Cargo.toml                 # PyO3 (abi3-py311) + numpy; zero unnecessary crates
│   └── src/
│       ├── lib.rs                 # PyO3 bindings (py.detach)
│       ├── graph.rs               # Core compact directed weighted graph (O(|V|+|E|))
│       ├── id_map.rs              # Direct lookup for dense IDs and a sparse fallback
│       ├── input.rs               # Typed NumPy blocks and row boundaries
│       ├── adjacency.rs           # Compact edge IDs and growable outgoing lists
│       ├── storage.rs             # Internal index and edge count types
│       ├── limits.rs              # Capacity and overflow checks before ingestion
│       ├── labels.rs              # Optional bidirectional label lookup by public ID
│       ├── mapping.rs             # Optional source microstate assignments
│       ├── query.rs               # ID selections, conditional probabilities and array blocks
│       ├── transfer.rs            # Bounded node, edge and assignment transfers
│       ├── operations.rs          # Count aggregation, removal and ranking
│       ├── counting.rs            # Boundary/gap-safe pairs, triples (R_tau), core sets
│       ├── estimators.rs          # Tarjan SCC, reversible MLE, flux lumping, dTRAM/TRAM
│       ├── ssd.rs                 # Classic PLoS 2009 SSD traversal
│       ├── cuts.rs                # Hoshen-Kopelman, Dinic max-flow / Gomory-Hu min-cut, cFEP & Z_{C,alpha}
│       └── paths.rs               # Graph propagation, TPT net-flux pathway peeling
├── metabasis/
│   ├── __init__.py                # Clean top-level API + PyUnitWizard policy guard
│   ├── _smonitor.py               # MTB-* diagnostic & error catalog
│   ├── _depdigest.py              # Optional dependency registry (matplotlib, anywidget, deeptime, networkx)
│   ├── _private/
│   │   ├── arguments.py           # ArgDigest registry and validators
│   │   ├── queries.py             # Shared query and block conventions
│   │   └── units.py               # Physical vs reduced lag/rate/energy helpers
│   ├── projection/
│   │   ├── tica.py                # Generic boundary-safe TICA
│   │   └── vamp.py                # Variational score & VAMP projection
│   ├── discretization/
│   │   ├── grid.py                # Periodic & non-periodic d-dimensional regular cells
│   │   ├── clustering.py          # k-means, regular-space, k-centers, density-peak
│   │   └── core_sets.py           # Core-set / milestoning trajectory assignment
│   ├── network/
│   │   ├── transition_network.py  # Core directed weighted graph TransitionNetwork (graph-first!)
│   │   ├── rate_network.py        # Continuous-time sister graph RateNetwork (master eq. / KTN)
│   │   └── estimators.py          # Count graph, active SCC, direct / reversible MLE / Bayesian
│   ├── basins/
│   │   ├── ssd.py                 # Classic PLoS 2009 SSD interface
│   │   ├── pcca.py                # Spectral PCCA+ metastable decomposition
│   │   └── coarse_grain.py        # Flux-preserving graph lumping (Prada-Gracia Eqs. 4-5)
│   ├── hierarchies/
│   │   ├── disconnectivity.py     # Nodal Hoshen-Kopelman & Krivov-Karplus min-cut disconnectivity graphs
│   │   └── temporal.py            # Temporal basin hierarchy via propagated graphs + SSD
│   ├── cut_profiles/
│   │   ├── cfep.py                # Cut-based free-energy profiles F_cut (Krivov & Karplus / Caflisch)
│   │   └── diffusion.py           # Generalized Z_{C,alpha}, D(x), natural coordinates & diffusive optimality
│   ├── validation/
│   │   ├── markovianity.py        # Park-Pande R_tau, Chapman-Kolmogorov test & D_KL
│   │   └── timescales.py          # Implied timescales (ITS) & uncertainty envelopes
│   ├── kinetics/
│   │   ├── mfpt.py                # Mean escape times, exact discrete/continuous MFPT, master equation
│   │   └── tpt.py                 # Committors q+/q-, reactive fluxes, dominant paths
│   ├── nonmarkov/
│   │   ├── hmm.py                 # Projected / Hidden Markov Models (Baum-Welch / reversible)
│   │   └── higher_order.py        # 2nd-order transition tensors & memory diagnostics
│   ├── reweighting/
│   │   ├── dtram.py               # Discrete multi-ensemble TRAM
│   │   └── tram.py                # Full frame-level multi-ensemble TRAM
│   ├── viz/
│   │   ├── scene.py               # Pure-data JSON scene builders (graphs, trees, cFEP, fluxes)
│   │   ├── static.py              # Publication matplotlib renderers (@dep_digest)
│   │   └── interactive.py         # D3.js / anywidget interactive Jupyter & HTML explorers (@dep_digest)
│   └── io/
│       ├── _common.py             # HDF5 backend, filters and atomic publication
│       ├── _rows.py               # Checked CSR row reads and paired queries
│       ├── _snapshot.py           # CSR snapshots and graph restoration
│       ├── _tables.py             # UTF-8 tables and paged lookup indexes
│       ├── _validation.py         # Structural checks and full scans
│       ├── view.py                # Read-only TransitionNetworkView and batched queries
│       ├── trajectory.py          # Stream discrete IDs and labels into the Rust counter
│       └── export.py              # Export to NetworkX / SciPy sparse / JSON / GraphML
├── tests/                         # Fast deterministic unit, exact-algebra, and physical tests
└── docs/                          # Sphinx + MyST-NB documentation & interactive tutorials
```

---

## 3. Core graph data model and trajectory contract

The [TransitionNetwork design](TRANSITION_NETWORK.md) defines the construction
API, counting invariants and storage decisions.

### Graph and trajectory contract

- A transition $i \to j$ increments the source and the directed edge by the
  same amount. Both endpoints exist after insertion. A self-loop increments
  its node once. An explicit visit increments only the node.
- Trajectories share a state assignment and a sampling interval. Independent
  inputs and `-1` gaps break continuity. Only `extend_trajectory` carries the
  previous endpoint into a new block. Consecutive equal states are counted
  together, including self-loops across block boundaries.
- Numeric NumPy matrices cross the Python boundary as a single array.
  Rust borrows one array at a time and counts bounded native blocks outside
  the GIL. Python validates ordinary integer lists and encodes mixed labels.
- Public IDs use a direct lookup table for populated low ranges and a hash
  map for sparse IDs. Growing the table preserves the original node order.
- Rust stores a 64-bit count and up to seven outgoing edge IDs on each node.
  Larger neighborhoods use growable vectors. The
  [storage mode](TRANSITION_NETWORK.md#storage-modes) selects the widths of
  internal references and edge counts. Rust specializes the same algorithms
  for each combination. Public IDs retain their 64-bit range. A compact
  incoming index references the same edge records and is built on demand.
  Topology changes invalidate it. Weight updates preserve it. The
  [storage measurements](TRANSITION_NETWORK.md#measurements-behind-the-decision)
  explain the trade-offs.
- Compact indices remain stable under growth. In-place grouping and
  `remove_nodes` compact existing buffers and can renumber internal indices.
  `original_ids` maps them to current public IDs. Grouping maps both ends of
  each edge. Removal subtracts the outgoing counts lost by surviving sources.
- Network transformations that support both modes use the keyword-only
  `in_place` flag. The default `True` updates the receiver and returns
  `None`. With `False`, the transformation returns an independent network.
  `group_nodes` normalizes one group or multiple disjoint groups into a
  single batch. Rust reuses the original buffers for in-place edits and
  builds the result directly from the mapping for independent networks.
- `ascent_candidates()` makes one native pass over the outgoing lists.
  Only positive non-self counts are eligible. Zero counts remain visible
  in structural rankings. The result follows `original_ids` order. Basin
  assignment and path tracing belong to the analysis layer.
- The [SSD research draft](drafts/ssd-successor/ssd-successor.pdf) separates
  graph operations from path measurements. A snapshot supplies counts for
  its own lag. Direct tests of longer histories, survival and first hits
  need ordered segments from the caller or an [optional trajectory
  archive](IO.md#optional-trajectories). Keep the original microstate
  labels for internal mixing tests. Grouped counts alone lose this detail.
- [Unique labels](TRANSITION_NETWORK.md#unique-node-labels) resolve to public
  IDs at the Rust API boundary. Trajectories register new labels in first-seen
  order after reserving explicit IDs across the batch. Sparse indexes share
  the UTF-8 string for each labeled node. Numeric trajectory counting and
  graph traversals never need to access the label indexes.
- `node_probabilities` normalizes by total node weight. For each source,
  `transition_probabilities` normalizes by its outgoing strength. These
  snapshots leave the integer counts unchanged. Use `node_weight`,
  `edge_weight`, `in_edges` and `out_edges` for local queries. For larger
  selections, [array queries](TRANSITION_NETWORK.md#bulk-queries-and-iteration)
  read aligned pairs in Rust or selected CSR rows on disk. The two
  implementations share the same argument and normalization rules.
- The optional [reverse microstate mapping](TRANSITION_NETWORK.md#reverse-assignment)
  uses the same compressed row layout as incoming adjacency with its
  own lifetime. One index stores source IDs and the other stores edge IDs.

### Persistence and file access

The [I/O guide](IO.md) defines `.h5mtb` as the native HDF5 container.
It stores a network snapshot and can include the original discrete
trajectories. Outgoing edges use CSR on disk for local reads. Loading
restores the growable Rust graph from counts. Opening a read-only view
keeps datasets on disk. Counting input trajectories is a separate operation.
Keep schema handling in `metabasis.io` and reuse the Rust graph operations
for bulk transfer and counting without building Python dictionaries of
all nodes and edges.

The [h5mtb schema](H5MTB.md) stores a tracked source catalogue independently
of the optional frame sequence. Rust composes the [microstate assignment](IO.md#mapping-contract)
with each grouping and removal when tracking is enabled. A caller can
project discrete observations onto the current network without retaining
all intermediate graphs. LandscapeMT owns the correspondence from each
observation to a molecular structure.

Keep HDF5 and filter dependencies scoped to I/O through `depdigest`.
Validate file options through `argdigest`, report paths, datasets and
failed checks through `smonitor`, and normalize time units with
`pyunitwizard`. Basic in-memory graph operations require no file backend.

### Planned views and extensions

- Optional node coordinates and metadata can associate states with grid cell
  centers or cluster centroids for visualization.
- **Lazy algebraic views**
  - `net.to_sparse_matrix(convention="column")` returns $\mathbf{S}$ where
    $S_{ij} = P(i \mid j)$ (Prada-Gracia Eq. 1: $\vec{v}(t+\Delta t) = \mathbf{S}\vec{v}(t)$).
  - `net.to_sparse_matrix(convention="row")` returns $\mathbf{T} = \mathbf{S}^\top$
    where $T_{ij} = P(j \mid i)$ (SciPy / `deeptime` convention).
  - `net.to_equilibrium_flux_graph()` returns the symmetric undirected capacity
    graph $c_{ij} = \frac{1}{2}(C_{ij} + C_{ji})$ (or $\pi_i P_{ji}$) used by
    min-cut disconnectivity graphs and cFEP.

- Lagged pairs and triples must remain entirely within continuous segments.
  Future frame or trajectory weights will need explicit alignment and a
  separate definition of weighted statistics.

---

## 4. Provider–consumer boundary with `LandscapeMT`

| Responsibility | Owner |
| --- | --- |
| Molecular loading, selections, dihedrals, contacts, periodic geometry, `structure_indices` | **`MolSysMT`** / **`LandscapeMT`** |
| Equilibrium profiles $\Delta F(\xi)$, explicit basins, MBAR/WHAM, metadynamics, Hummer–Szabo, WESTPA, `BenchLab` | **`LandscapeMT`** |
| Generic numeric TICA/VAMP & clustering, graph-first `TransitionNetwork` & `RateNetwork`, classic SSD and basin discovery, nodal & min-cut disconnectivity graphs, temporal hierarchies, cFEP & Krivov diffusion $D(x)$, $R_\tau$ / CK / $D_{\mathrm{KL}}$, reversible MLE, PCCA+, core sets / milestoning, HMM, MFPT, TPT, dTRAM/TRAM, static & D3.js interactive viz | **`Metabasis`** |
| Mapping Metabasis microstate/basin/path outputs back to representative molecular conformers, `structure_indices`, and linked `MolSysViewer` 3D views | **`LandscapeMT`** (thin molecular orchestration layer over `Metabasis`) |
