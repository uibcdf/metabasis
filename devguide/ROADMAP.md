# Metabasis roadmap

Development follows incremental, test-qualified milestones so each scientific
capability is verified against analytical and synthetic references before
moving to the next layer.

## Milestone 0 — Repository foundation & MolSysSuite alignment
- Finalize `devguide/` (`SCIENTIFIC_PLAN.md`, `ARCHITECTURE.md`, `ROADMAP.md`).
- Scaffold Python package + Rust extension (`pyproject.toml` with
  `setuptools-rust`, `debug = false`, `PyO3` `abi3-py311`), `pytest`, `ruff`,
  and `smonitor`/`argdigest`/`depdigest`/`pyunitwizard` integration.
- Prepare central MolSysSuite admission proposal (`suite.toml` registration)
  once the core API contract stabilizes.

## Milestone 1 — Core `TransitionNetwork` & Rust counting engine
- Boundary- and gap-safe lagged transition counting in Rust (`counting.rs`).
- Periodic and non-periodic regular grid discretization (`discretization.py`).
- Tarjan strongly connected component extraction, direct empirical estimator,
  and reversible MLE estimator (`estimators.rs`).
- Exact discrete-chain regression test suite (4–6 state analytical Markov
  chains, split/gapped trajectories, biased-start short trajectories).

## Milestone 2 — Graph-first CMN, SSD & Hierarchies (Prada-Gracia et al., 2009)
- Rust-accelerated **Stochastic Steepest Descent (SSD)** ($O(2DN)$) and
  flux-preserving coarse-grained network lumping (`basins/ssd.py`,
  `basins/coarse_grain.py`).
- **Free-energy disconnectivity dendrogram** via Hoshen–Kopelman Union–Find
  (`hierarchies/free_energy.py`).
- **Temporal basin hierarchy** via sparse $[\mathbf{S}(\Delta t)]^m$ + SSD
  (`hierarchies/temporal.py`).
- **Markovianity & memory validation**: Park–Pande $R_\tau$ (Rust triple
  counter) and Chapman–Kolmogorov $D_{\mathrm{KL}}(\mathbf{S}(n\tau)\|\mathbf{S}(\tau)^n)$
  (`validation/markovianity.py`).
- **Acceptance milestone**: end-to-end reproduction of Figures 1–2 and S1–S2
  of Prada-Gracia et al. (2009) on `HierarchicalFunnel2D` (from
  `LandscapeMT` BenchLab) and Figures 3–5 on alanine dipeptide.

## Milestone 3 — Spectral MSM, PCCA+, MFPT & Transition Path Theory
- Spectral eigendecomposition, implied timescales (`validation/timescales.py`),
  and uncertainty estimation (trajectory/block jackknife and Bayesian
  Dirichlet sampling).
- **PCCA+** metastable macrostates (`basins/pcca.py`) with direct comparison
  utilities against SSD basins.
- Exact **MFPT** linear solver & mean escape times (`kinetics/mfpt.py`).
- **Transition Path Theory (TPT)**: forward/backward committors, net reactive
  fluxes, reactive rates, and dominant pathway decomposition (`kinetics/tpt.py`).
- Cross-validation against `LandscapeMT` exact Pontryagin references
  (`1d/asymmetric_double_well`, `1d/multiwell` Prinz 4-well) and optional
  `deeptime` numerical checks.

## Milestone 4 — Non-Markovian networks (Core sets, Milestoning & HMM)
- **Core-set / milestoning** state assignment and network construction
  (`nonmarkov/core_sets.py`), demonstrating recrossing-bias elimination.
- **Hidden / Projected Markov Models (HMM)** (`nonmarkov/hmm.py`) qualified on
  `2d/hidden_slow_coordinate` where naive 1D Markov models fail CK and $R_\tau$.
- Higher-order transition tensor utilities (`nonmarkov/higher_order.py`).

## Milestone 5 — `LandscapeMT` Phase 2 integration & documentation
- Wire `Metabasis` into `LandscapeMT` Phase 2 workflows with full
  `MolSysMT` `structure_indices` preservation, `PyUnitWizard` physical time
  units, and representative conformer extraction.
- Publish Sphinx + MyST-NB documentation site and BenchLab studies across
  synthetic and biomolecular reference systems (`pentalanine`,
  `alanine_dipeptide`, `met_enkephalin`).
