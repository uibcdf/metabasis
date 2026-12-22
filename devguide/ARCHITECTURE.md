# Metabasis initial architecture

## 1. Design principles

1. **Graph-first core data model**: `TransitionNetwork` is the single central
   immutable/inspectable object shared across all submodules (SSD, dendrograms,
   MSM, PCCA+, TPT, HMM, and validation).
2. **Molecule-agnostic boundary**: Metabasis never imports `molsysmt`, never
   parses molecular topologies, and operates strictly on integer state
   trajectories, optional coordinate arrays (for regular grid discretization),
   sparse count/transition matrices, and optional scalar physical lag units.
3. **Rust numerical engine, ergonomic Python API**: heavy loops (boundary-safe
   lagged counting, higher-order triple counting for $R_\tau$, reversible MLE
   fixed-point iteration, $O(2DN)$ SSD traversal, Hoshen–Kopelman Union–Find,
   sparse power propagation, and TPT path peeling) live in a lean Rust
   extension (`PyO3` `abi3-py311`, `setuptools-rust` with `debug = false`,
   releasing the GIL via `py.detach`).
4. **Native MolSysSuite support-library contract**:
   - **`smonitor`**: structured warnings and errors (`MTB-E*` / `MTB-W*`),
     separating invalid contracts from statistical/physical warnings (e.g.,
     disconnected components, high non-Markovian memory $R_\tau$, detailed-
     balance violations, low transition counts).
   - **`argdigest`**: centralized registry-style argument validation and
     normalization (`DIGESTION_STYLE = "registry"`).
   - **`depdigest`**: explicit optional-dependency governance (`deeptime` for
     optional cross-validation, `networkx` for graph export, `matplotlib` for
     plotting helpers).
   - **`pyunitwizard`**: seamless support for both dimensionless lag/times and
     physical time units (`ps`, `ns`, `us`, `1/ns`, `kJ/mol`, `kcal/mol`, `K`).
   - **`ackredit`** (optional): automatic method-level bibliographic
     attribution (Prada-Gracia et al. 2009 for CMN/SSD/hierarchies, Park &
     Pande 2006 for $R_\tau$, Prinz et al. 2011 for reversible MSM, Metzner et
     al. 2009 for TPT, etc.).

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
│   ├── Cargo.toml                 # PyO3 (abi3-py311) + numpy; zero bloat
│   └── src/
│       ├── lib.rs                 # PyO3 entry points (py.detach)
│       ├── counting.rs            # Boundary-safe lagged pairs, triples (R_tau), core-set milestoning
│       ├── estimators.rs          # Strongly connected components (Tarjan), reversible MLE, coarse-graining
│       ├── ssd.rs                 # O(2DN) Stochastic Steepest Descent & Hoshen-Kopelman dendrograms
│       └── paths.rs               # Sparse matrix powers, TPT net-flux pathway decomposition
├── metabasis/
│   ├── __init__.py                # Clean top-level API + PyUnitWizard policy guard
│   ├── _smonitor.py               # MTB-* diagnostic & error catalog
│   ├── _depdigest.py              # Optional dependency registry (deeptime, networkx, ...)
│   ├── _private/
│   │   ├── arg_digestion/         # ArgDigest registry & validators
│   │   └── units.py               # Physical vs reduced lag/energy unit helpers
│   ├── network/
│   │   ├── transition_network.py  # Core TransitionNetwork class (CSR sparse S, C, pi, metadata)
│   │   ├── discretization.py      # Regular grid/cell binning (periodic & non-periodic), core sets
│   │   └── estimators.py          # Count matrix, active set, direct / reversible MLE / Bayesian
│   ├── basins/
│   │   ├── ssd.py                 # Stochastic Steepest Descent (Prada-Gracia 2009)
│   │   ├── pcca.py                # Spectral PCCA+ metastable decomposition
│   │   └── coarse_grain.py        # Flux-preserving network lumping (Eqs. 4-5)
│   ├── hierarchies/
│   │   ├── free_energy.py         # Free-energy disconnectivity dendrogram (Hoshen-Kopelman)
│   │   └── temporal.py            # Temporal basin hierarchy via [S(dt)]^m + SSD
│   ├── validation/
│   │   ├── markovianity.py        # Park-Pande R_tau, Chapman-Kolmogorov test & D_KL
│   │   └── timescales.py          # Implied timescales (ITS) & uncertainty envelopes
│   ├── kinetics/
│   │   ├── mfpt.py                # Exact MFPT linear solver, mean escape times, master equation
│   │   └── tpt.py                 # Forward/backward committors, reactive fluxes, dominant paths
│   ├── nonmarkov/
│   │   ├── core_sets.py           # Core-set / milestoning trajectories & networks
│   │   ├── hmm.py                 # Projected / Hidden Markov Models (Baum-Welch / reversible)
│   │   └── higher_order.py        # 2nd-order transition tensors & memory diagnostics
│   └── io/
│       └── export.py              # Export to NetworkX / SciPy sparse / JSON metadata
├── tests/                         # Fast deterministic unit, exact-algebra, and physical tests
└── docs/                          # Sphinx + MyST-NB documentation & tutorials
```

---

## 3. Core data structures and conventions

### Indexing and matrix convention
- Internally, transition matrices $\mathbf{S}$ are stored in **SciPy CSR sparse
  format** (`scipy.sparse.csr_matrix`) so networks with $10^3\text{–}10^5$
  micro-cells remain memory- and CPU-efficient.
- **Explicit orientation contract**: adopt one consistent convention everywhere
  and expose clear helper properties rather than ambiguous transposes.
  - Recommended default for Python/SciPy ecosystem interoperability: **row-stochastic**
    $T_{ij} = P(j \text{ at } t+\Delta t \mid i \text{ at } t)$ ($\sum_j T_{ij} = 1$,
    $\boldsymbol{\pi}^\top \mathbf{T} = \boldsymbol{\pi}^\top$), while
    documenting explicitly the transpose equivalence $S_{ji} = T_{ij}$ to
    Prada-Gracia et al. (2009) Eq. (1) ($\vec{v}(t+\Delta t) = \mathbf{S}\vec{v}(t)$).
  - Every `TransitionNetwork` exposes `transition_matrix` (`T`, row-stochastic),
    `column_stochastic_matrix` (`S = T.T`), `count_matrix` (`C`),
    `stationary_distribution` (`pi`), `active_states` (mapping local node IDs
    back to original microstate/cell labels), `lag`, and `is_reversible`.

### Trajectory input contract
All trajectory-accepting entry points accept a **list of 1D integer arrays**
(or a 2D array of shape `(n_trajectories, n_frames)` or a single 1D array),
preserving trajectory boundaries strictly:
- Gaps or invalid frames may be marked with a sentinel (default `-1`), and
  lagged pairs $(x_t, x_{t+\tau})$ are counted **only** when both endpoints lie
  in the same continuous trajectory and neither is `-1`.
- Optional per-trajectory or per-frame weights are validated for exact shape
  alignment before counting.

---

## 4. Provider–consumer boundary with `LandscapeMT`

| Responsibility | Owner |
| --- | --- |
| Molecular loading, selections, dihedrals, contacts, periodic geometry, `structure_indices` | **`MolSysMT`** / **`LandscapeMT`** |
| Equilibrium profiles $\Delta F(\xi)$, explicit basins, MBAR/WHAM, metadynamics, rare events, `BenchLab` | **`LandscapeMT`** |
| Transition-network construction, SSD, free-energy & temporal hierarchies, $R_\tau$ / CK / $D_{\mathrm{KL}}$, reversible MLE, PCCA+, core sets / milestoning, HMM, MFPT, TPT | **`Metabasis`** |
| Mapping Metabasis microstate/basin labels back to representative molecular structures & `structure_indices` | **`LandscapeMT`** (thin orchestration wrapper over `Metabasis`) |

This separation mirrors MolSysSuite's modular reusable-tool architecture:
`LandscapeMT` delegates graph-based kinetics and basin topology to `Metabasis`
without duplicating algorithms, while `Metabasis` remains completely usable
without installing `MolSysMT` or any biomolecular stack.
