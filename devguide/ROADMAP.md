# Metabasis roadmap

Development follows incremental, test-qualified milestones so every scientific
capability is verified against exact analytical graphs and `LandscapeMT`
BenchLab references before moving to the next layer.

## Milestone 0 — Repository foundation & MolSysSuite alignment
- Lock in `devguide/` (`SCIENTIFIC_PLAN.md`, `ARCHITECTURE.md`, `ROADMAP.md`).
- Scaffold Python package + Rust extension (`pyproject.toml` with
  `setuptools-rust`, `debug = false`, `PyO3` `abi3-py311`), `pytest`, `ruff`,
  and `smonitor` / `argdigest` / `depdigest` / `pyunitwizard` integration.
- Complete central MolSysSuite admission (`MolI/MolSysSuite#148` /
  `suite.toml` registration) as the core package foundation stabilizes.

## Milestone 1 — Graph-first `TransitionNetwork`, Rust graph core & discretization
- [x] Implement [TransitionNetwork construction](TRANSITION_NETWORK.md) from
  trajectories or an empty graph with `add_transition` and `add_visit`. Verify
  that overlapping fragments and streamed blocks reproduce the original weights.
- [x] Support [unique labels](TRANSITION_NETWORK.md#unique-node-labels) and
  mixed trajectories. Verify that labels keep their IDs across independent
  rows and streamed blocks and respect explicit IDs in the same batch.
- [x] Store node counts inline and build the compact incoming index on demand.
  Verify grouped networks, node removal, independent copying and weight
  rankings against exact counts and relabeled trajectories.
- [x] Compact edge references, store short outgoing lists inside nodes and
  count runs of repeated states. Compare memory, construction, lookup and
  traversal with [reproducible Rust benchmarks](../benchmarks/layout/README.md).
- [x] Support `standard`, `compact` and `large` graph storage, independent
  conversion and overflow checks before counting or merging nodes.
- [x] Add direct NumPy matrix input, bounded 32-bit conversion, adaptive
  ID lookup, batched in-place grouping and a native candidate sweep.
- [x] Benchmark the [HDF5 layout on disk](../benchmarks/h5mtb/README.md)
  and select [initial compression and chunk sizes](IO.md#disk-benchmarks-and-defaults).
- [x] Add [optional tracking of original microstates](IO.md#mapping-contract)
  from construction through growth, grouping, removal and copying.
- [x] Implement [h5mtb 1.0](H5MTB.md) snapshot transfer, checked storage
  conversion, continuation, [atomic saves and validation](IO.md#safe-writes-and-validation).
- [x] Stream [discrete trajectories](IO.md#streaming-trajectory-input) and
  offset tables. Test [state identity across files](IO.md#state-identity-across-files)
  and [projection of optional archives](IO.md#optional-trajectories).
- [x] Add [read-only graph access](IO.md#partial-access-by-node) and repeat
  the [end-to-end benchmarks](IO.md#delivery-and-acceptance-tests) through
  the public API, including conversion to and from Rust.
- [x] Add [bounded NumPy query and traversal APIs](TRANSITION_NETWORK.md#bulk-queries-and-iteration),
  reverse membership lookup, consistent validation and an observed-edge
  requirement for kinetic ascent. Measure bulk queries and sparse index writes.
- Native compact directed weighted graph in Rust (`graph.rs`, $O(|V| + |E|)$)
  with boundary- and gap-safe lagged pair/triple counting (`counting.rs`).
- Periodic and non-periodic regular grid discretization (`discretization/grid.py`)
  plus generic numeric **TICA / VAMP** (`projection/`) and generic clustering
  (*k-means*, *regular-space*, *density-peak*; `discretization/clustering.py`).
- Tarjan strongly connected component extraction, direct empirical estimator,
  reversible MLE estimator, and lazy `to_sparse_matrix(convention=...)`.
- Exact discrete-graph regression test suite (analytical 4–6 state graphs,
  split/gapped trajectories, biased-start short trajectories).

## Milestone 2 — Classic SSD, basin discovery and hierarchies

### Reproduce the 2009 reference

- Implement **classic SSD** (`method="plos2009"`) with its $2D$ stopping
  rule and reproducible random ties. Measure edge ranking separately from
  the descent. Aggregate the stationary fluxes of each partition.
- **Free-energy disconnectivity graphs**: both nodal Hoshen–Kopelman
  percolation (Prada-Gracia 2009) and **equilibrium max-flow / min-cut
  Gomory–Hu disconnectivity graphs** (Krivov & Karplus 2002, 2004).
- **Temporal basin hierarchy** via propagated networks ($[\mathbf{S}(\Delta t)]^m$)
  + SSD (`hierarchies/temporal.py`).
- Reproduce the Park–Pande $R_{t_m}$ and Chapman–Kolmogorov
  $D_{\mathrm{KL}}$ checks in Text S1. Compare Figures 1–2 and S1–S2 of
  Prada-Gracia et al. (2009) against `HierarchicalFunnel2D` in `LandscapeMT`
  BenchLab and Figures 3–5 against alanine dipeptide.

### Investigate a successor

- [x] Document the [working hypothesis and counterexamples](drafts/ssd-successor/ssd-successor.pdf)
  and provide [reproducible calculations](drafts/ssd-successor/ssd-successor.tex).
- [ ] Turn the exact examples into benchmark cases. Include a flat landscape,
  hidden slow motion, four-frame memory and a system with no resolved split.
- [ ] Compare graph proposals on the same data. Measure persistence,
  predictive loss, internal mixing, first exits and returns. Test how results
  change under neutral refinements, rare visits and changes in sampling lag.
- [ ] Choose the resolution and validation protocol before viewing reference
  labels. Test the resulting partitions on independent runs. Report competing
  assignments and times at which the evidence is inconclusive.
- [ ] Measure runtime and peak memory on sparse graphs up to millions of nodes
  before selecting a production algorithm.

## Milestone 3 — Cut-based profiles (cFEP), Krivov diffusion $D(x)$, and interactive viz v1
- **Cut-based Free Energy Profiles (cFEP)** (`cut_profiles/cfep.py`) along
  partition-function, committor, MFPT, or custom coordinates.
- **Generalized cut profiles $Z_{C,\alpha}$**, **position-dependent diffusion
  $D(x)$**, **natural coordinate transformation**, and **diffusive optimality /
  subdiffusion diagnostics** (Krivov 2010–2018; `cut_profiles/diffusion.py`).
- First release of **`metabasis.viz`**: pure-data JSON scene export, static
  `matplotlib` renderers (disconnectivity graphs, dendrograms, cFEP, $D(x)$),
  and **interactive D3.js / `anywidget`** network & disconnectivity explorers
  in JupyterLab.

## Milestone 4 — Continuous-time `RateNetwork`, spectral MSM, PCCA+, MFPT & TPT
- Sister continuous-time **`RateNetwork`** (`network/rate_network.py`,
  supporting Prada-Gracia Eq. 6 master equations and KTN rate imports).
- Spectral implied timescales (`validation/timescales.py`), trajectory/block
  jackknife and Bayesian Dirichlet uncertainties, and **PCCA+** (`basins/pcca.py`).
- Exact **MFPT** solvers (`kinetics/mfpt.py`) and **Transition Path Theory
  (TPT)** committors, net reactive fluxes, and dominant pathway decomposition
  (`kinetics/tpt.py`), with interactive flux visualization.
- Cross-validation against `LandscapeMT` exact Pontryagin references
  (`1d/asymmetric_double_well`, `1d/multiwell` Prinz 4-well) and optional
  `deeptime` checks.

## Milestone 5 — Non-Markovian networks (Core sets, Milestoning, HMM) & multi-ensemble dTRAM / TRAM
- **Core-set / milestoning** transition networks (`discretization/core_sets.py`)
  and **Hidden / Projected Markov Models (HMM)** (`nonmarkov/hmm.py`) qualified
  on `2d/hidden_slow_coordinate`.
- Second-order transition tensors (`nonmarkov/higher_order.py`).
- Rust-accelerated **dTRAM** and **TRAM** multi-ensemble transition-network
  estimators (`reweighting/dtram.py`, `reweighting/tram.py`), qualified on
  high-barrier umbrella simulations (`1d/asymmetric_double_well` $14\,RT$
  negative case).

## Milestone 6 — `LandscapeMT` Phase 2 & 3 integration and documentation site
- Wire `Metabasis` into `LandscapeMT` Phase 2 (kinetics/CMN/SSD/MSM/TPT/cFEP)
  and Phase 3 (TRAM/dTRAM), preserving full `MolSysMT` `structure_indices`
  traceability and linking interactive Metabasis network views to 3D conformers
  in `MolSysViewer`.
- Publish Sphinx + MyST-NB documentation with interactive D3.js demos across
  synthetic and biomolecular reference systems.
