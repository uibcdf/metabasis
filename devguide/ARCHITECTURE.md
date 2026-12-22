# Metabasis initial architecture

## 1. Design principles

1. **Sparse directed weighted graph first (never dense matrices)**:
   `TransitionNetwork` is stored natively in Rust as a compact directed
   weighted graph ($O(|V| + |E|)$ memory: node weights $P_i$, directed edge
   lists $(u \to v)$ with raw transition counts $C_{u \to v}$ and transition
   probabilities $P_{vu} = P(v \mid u)$ matching Prada-Gracia et al., 2009).
   Sparse algebraic matrices (`scipy.sparse.csr_matrix`) are materialized
   **lazily on demand** via `to_sparse_matrix(convention="column" | "row")`
   only for spectral or linear-system algorithms (ITS, PCCA+, MFPT, TPT).
2. **Continuous-time sister graph (`RateNetwork`)**:
   A lightweight directed weighted graph storing transition rates $k_{u \to v}$
   (in physical $\text{time}^{-1}$ units via `PyUnitWizard` or reduced units)
   supports coarse-grained master equations (Prada-Gracia Eq. 6), continuous-
   time kinetics, and Kinetic Transition Network imports without complicating
   the discrete-time core.
3. **Molecule-agnostic numeric boundary**:
   Metabasis includes generic numeric projection (**TICA / VAMP**) and
   clustering (*regular grid*, *k-means*, *regular-space*, *density-peak*,
   *core sets*) operating strictly on `numpy` arrays and integer state
   trajectories—never importing `molsysmt` or molecular file formats.
4. **Lean Rust numerical kernel + ergonomic Python API**:
   Performance-critical graph algorithms (boundary-safe pair/triple counting,
   Tarjan SCC, reversible MLE, classic & improved SSD, Hoshen–Kopelman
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
│   └── ROADMAP.md
├── rust/
│   ├── Cargo.toml                 # PyO3 (abi3-py311) + numpy; zero unnecessary crates
│   └── src/
│       ├── lib.rs                 # PyO3 bindings (py.detach)
│       ├── graph.rs               # Core compact directed weighted graph (O(|V|+|E|))
│       ├── counting.rs            # Boundary/gap-safe pairs, triples (R_tau), core sets
│       ├── estimators.rs          # Tarjan SCC, reversible MLE, flux lumping, dTRAM/TRAM
│       ├── ssd.rs                 # Classic PLoS 2009 SSD + improved noise-robust SSD
│       ├── cuts.rs                # Hoshen-Kopelman, Dinic max-flow / Gomory-Hu min-cut, cFEP & Z_{C,alpha}
│       └── paths.rs               # Graph propagation, TPT net-flux pathway peeling
├── metabasis/
│   ├── __init__.py                # Clean top-level API + PyUnitWizard policy guard
│   ├── _smonitor.py               # MTB-* diagnostic & error catalog
│   ├── _depdigest.py              # Optional dependency registry (matplotlib, anywidget, deeptime, networkx)
│   ├── _private/
│   │   ├── arg_digestion/         # ArgDigest registry & validators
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
│   │   ├── ssd.py                 # Classic PLoS 2009 SSD + improved general-graph SSD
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
│       └── export.py              # Export to NetworkX / SciPy sparse / JSON / GraphML
├── tests/                         # Fast deterministic unit, exact-algebra, and physical tests
└── docs/                          # Sphinx + MyST-NB documentation & interactive tutorials
```

---

## 3. Core graph data model and trajectory contract

### Directed graph structure (`TransitionNetwork`)
- **Nodes**: integer indices $0, \dots, N-1$ carrying `original_ids` (mapping
  back to grid cell indices or cluster IDs), normalized `node_weights` ($P_i$),
  optional `node_coordinates` (cell centers / cluster centroids for spatial
  layout and plotting), and per-node attributes.
- **Directed edges**: stored compactly in Rust by outgoing (`out_edges(u)`) and
  incoming (`in_edges(v)`) adjacency lists, each edge $(u \to v)$ carrying its
  transition count $C_{u \to v}$ and transition probability $P_{vu} = P(v \mid u)$
  (matching Prada-Gracia et al. 2009 notation unambiguously because edge
  direction is explicit: `source = u`, `target = v`).
- **Lazy algebraic views**:
  - `net.to_sparse_matrix(convention="column")` returns $\mathbf{S}$ where
    $S_{ij} = P(i \mid j)$ (Prada-Gracia Eq. 1: $\vec{v}(t+\Delta t) = \mathbf{S}\vec{v}(t)$).
  - `net.to_sparse_matrix(convention="row")` returns $\mathbf{T} = \mathbf{S}^\top$
    where $T_{ij} = P(j \mid i)$ (SciPy / `deeptime` convention).
  - `net.to_equilibrium_flux_graph()` returns the symmetric undirected capacity
    graph $c_{ij} = \frac{1}{2}(C_{ij} + C_{ji})$ (or $\pi_i P_{ji}$) used by
    min-cut disconnectivity graphs and cFEP.

### Trajectory input contract
All trajectory-accepting entry points accept a **list of 1D integer arrays**
(or a 2D array `(n_trajectories, n_frames)` or a single 1D array) and preserve
trajectory boundaries strictly:
- Missing frames or transition-region gaps may be marked with sentinel `-1`;
  pairs $(x_t, x_{t+\tau})$ and triples $(x_t, x_{t+\tau}, x_{t+2\tau})$ are
  counted **only** when all endpoints belong to the same continuous trajectory
  and none equals `-1`.
- Optional per-trajectory or per-frame weights are validated for exact length
  alignment before counting.

---

## 4. Provider–consumer boundary with `LandscapeMT`

| Responsibility | Owner |
| --- | --- |
| Molecular loading, selections, dihedrals, contacts, periodic geometry, `structure_indices` | **`MolSysMT`** / **`LandscapeMT`** |
| Equilibrium profiles $\Delta F(\xi)$, explicit basins, MBAR/WHAM, metadynamics, Hummer–Szabo, WESTPA, `BenchLab` | **`LandscapeMT`** |
| Generic numeric TICA/VAMP & clustering, graph-first `TransitionNetwork` & `RateNetwork`, classic + improved SSD, nodal & min-cut disconnectivity graphs, temporal hierarchies, cFEP & Krivov diffusion $D(x)$, $R_\tau$ / CK / $D_{\mathrm{KL}}$, reversible MLE, PCCA+, core sets / milestoning, HMM, MFPT, TPT, dTRAM/TRAM, static & D3.js interactive viz | **`Metabasis`** |
| Mapping Metabasis microstate/basin/path outputs back to representative molecular conformers, `structure_indices`, and linked `MolSysViewer` 3D views | **`LandscapeMT`** (thin molecular orchestration layer over `Metabasis`) |
