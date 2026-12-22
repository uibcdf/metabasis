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
- Native compact directed weighted graph in Rust (`graph.rs`, $O(|V| + |E|)$)
  with boundary- and gap-safe lagged pair/triple counting (`counting.rs`).
- Periodic and non-periodic regular grid discretization (`discretization/grid.py`)
  plus generic numeric **TICA / VAMP** (`projection/`) and generic clustering
  (*k-means*, *regular-space*, *density-peak*; `discretization/clustering.py`).
- Tarjan strongly connected component extraction, direct empirical estimator,
  reversible MLE estimator, and lazy `to_sparse_matrix(convention=...)`.
- Exact discrete-graph regression test suite (analytical 4–6 state graphs,
  split/gapped trajectories, biased-start short trajectories).

## Milestone 2 — CMN, classic & improved SSD, and hierarchies (Prada-Gracia et al., 2009)
- Rust-accelerated **classic SSD** (`method="plos2009"`, $O(2DN)$) and
  flux-preserving coarse-grained graph lumping (`basins/ssd.py`,
  `basins/coarse_grain.py`).
- **Improved SSD** research track: general non-grid graphs (arbitrary node
  degrees), deterministic tie-breaking, and statistical noise-robustness on
  sparsely sampled edges.
- **Free-energy disconnectivity graphs**: both nodal Hoshen–Kopelman
  percolation (Prada-Gracia 2009) and **equilibrium max-flow / min-cut
  Gomory–Hu disconnectivity graphs** (Krivov & Karplus 2002, 2004).
- **Temporal basin hierarchy** via propagated networks ($[\mathbf{S}(\Delta t)]^m$)
  + SSD (`hierarchies/temporal.py`).
- **Memory & Markovianity validation**: Park–Pande $R_\tau$ and
  Chapman–Kolmogorov $D_{\mathrm{KL}}$ (`validation/markovianity.py`).
- **Acceptance milestone**: end-to-end reproduction of Figures 1–2 and S1–S2
  of Prada-Gracia et al. (2009) on `HierarchicalFunnel2D` (`LandscapeMT`
  BenchLab `2d/hierarchical_funnel`) and Figures 3–5 on alanine dipeptide.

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
