# Metabasis scientific plan

## 1. Mission and scientific objectives

**Metabasis** (*μετάβασις*, transition) provides a rigorous, high-performance
framework for studying the topology, thermodynamics, memory structure, and
kinetics of dynamical systems by mapping stochastic trajectories onto
**transition networks** and operating directly on the graph.

Its primary objectives are:

1. **Unify graph-first network topology and spectral transition theory** under
   one clean abstraction (`TransitionNetwork`): support both direct topological
   basin discovery on microscopic Conformational Markov Networks (CMNs;
   Prada-Gracia et al., 2009) and spectral Markov State Model (MSM) / PCCA+ /
   Transition Path Theory (TPT) workflows on the exact same object.
2. **Treat Markovianity as a measurable regime, not an untested assumption**:
   separate equilibrium/topological properties (which require detailed balance
   but not Markovianity) from dynamical propagation (which must be qualified
   with memory and Chapman–Kolmogorov diagnostics), and provide first-class
   non-Markovian models when memory persists.
3. **Deliver an independently maintained, Python 3.14+ / Rust-accelerated
   alternative** to archived (`PyEMMA`) or heavy C++/ML-coupled external
   stacks, while supporting optional numerical cross-validation against
   `deeptime`.
4. **Stay strictly domain-agnostic**: accept discrete state trajectories,
   grid/cell discretizations, or transition/count matrices from any stochastic
   process (synthetic Langevin dynamics, biomolecular MD via `LandscapeMT`,
   statistical physics, complex networks, or teaching).

---

## 2. Core mathematical object: the Transition Network

Given one or more discrete-state time series $\{x^{(r)}_t\}$ sampled at a
physical or reduced lag interval $\Delta t$ (with optional trajectory/frame
weights and explicit segment boundaries), Metabasis constructs a weighted,
directed **Transition Network**:

$$G(\Delta t) = \big(V,\; E,\; \mathbf{P},\; \mathbf{S}(\Delta t)\big),$$

where:
- **Nodes** $i \in V = \{1, \dots, N\}$ represent microscopic cells,
  microstates, or milestones (carrying stationary or empirical occupation
  weights $P_i$ with $\sum_i P_i = 1$).
- **Directed weighted edges** $(j \to i) \in E$ carry transition counts
  $C_{ij}(\Delta t)$ and column-stochastic (or row-stochastic, with an explicit
  documented convention) transition probabilities $S_{ij}(\Delta t) = P(i, t+\Delta t \mid j, t)$,
  including self-loops $S_{ii}$.
- **Detailed balance** $S_{ij} P_j = S_{ji} P_i$ defines the reversible
  equilibrium regime; non-reversible / driven networks are also representable
  explicitly rather than silently symmetrized.

In the biomolecular context (e.g., when consumed by `LandscapeMT`), a
microscopic `TransitionNetwork` whose nodes are conformational cells or
microstates is a **Conformational Markov Network (CMN)** (Prada-Gracia et al.,
*PLoS Comput Biol* 2009, `doi:10.1371/journal.pcbi.1000415`). When supplied
with continuous-time rates $K_{ij}$, the same graph representation bridges
smoothly to master-equation and Kinetic Transition Network analyses.

---

## 3. Core scientific capabilities

### Pillar 1 — Network construction, connectivity, and estimation
- **Boundary-safe transition counting**: count lagged pairs $(x_t, x_{t+\tau})$
  strictly within continuous trajectory segments; never create spurious counts
  across trajectory boundaries, restarts, or missing-frame gaps.
- **Discretization helpers**: uniform $d$-dimensional cell/grid binning (with
  optional periodic axes for angular coordinates such as $(\phi, \psi)$) and
  acceptance of pre-clustered microstate trajectories from external methods.
- **Graph connectivity and ergodicity checks**: Tarjan strongly connected
  components (active set extraction), dangling-node diagnostics, and explicit
  reporting of discarded states and sample coverage.
- **Transition-matrix estimators**:
  - Empirical direct counting (non-reversible, preserving net probability
    currents for driven/non-equilibrium checks).
  - Reversible Maximum Likelihood Estimator (MLE) enforcing detailed balance
    $S_{ij} \pi_j = S_{ji} \pi_i$ (iterative fixed-point / Trendelkamp-Schroer
    solver in Rust).
  - Bayesian / Dirichlet transition-matrix sampling and trajectory/block
    jackknife for calibrated uncertainties on all downstream observables.
  - Biased-start / Koopman-compatible estimation (where empirical frame
    frequencies do not equal stationary $\pi$, but the reversible transition
    matrix still recovers $\pi$ from short trajectories).

### Pillar 2 — Graph-first basin discovery and hierarchical organization
- **Stochastic Steepest Descent (SSD)** (Prada-Gracia et al., 2009):
  deterministic $O(2 D N)$ basin decomposition directly on the transition
  network by following maximum probability-flux links downhill ($S_{ml} > S_{lm}$),
  returning unique basins of attraction and local-minimum nodes without
  requiring a priori knowledge of saddle points, basin counts, or volume
  estimates.
- **Coarse-grained transition networks**: lump any node partition $\{\alpha\}$
  into a macrostate network via exact probability-flux aggregation:
  $$P_\alpha = \sum_{i \in \alpha} P_i, \qquad S_{\beta\alpha} = \frac{\sum_{i \in \alpha}\sum_{j \in \beta} S_{ji} P_i}{\sum_{i \in \alpha} P_i},$$
  preserving normalization and detailed balance, and exporting the resulting
  coupled master-equation rate matrix $k_{\beta\alpha} = S_{\beta\alpha}/\Delta t$.
- **Free-energy disconnectivity hierarchy**: bottom-up node activation by
  dimensionless free energy $F_i / k_B T = \ln P_w - \ln P_i$ using a fast
  Hoshen–Kopelman / Union–Find percolation sweep, producing exact
  disconnectivity dendrograms of basin emergence and merging barriers.
- **Temporal basin hierarchy**: apply Chapman–Kolmogorov matrix powers
  $\mathbf{S}(m\Delta t) = [\mathbf{S}(\Delta t)]^m$ across scales $m$ and run
  SSD at each resolution to track how micro-basins merge into metastable
  super-basins as a function of observation timescale.
- **Spectral metastability (PCCA+)**: fuzzy and crisp metastable macrostate
  decomposition from the dominant eigenvectors of reversible transition
  matrices, enabling direct head-to-head comparison between graph-first SSD
  basins and spectral PCCA+ macrostates.

### Pillar 3 — Memory and Markovianity validation
Markovianity is explicitly tested and quantified rather than assumed:
- **Park–Pande Shannon conditional-entropy memory fraction $R_\tau$**
  (Park & Pande, *J. Chem. Phys.* 2006; Prada-Gracia et al., 2009 Text S1):
  compare first-order $H_\tau(X_n \mid X_{n-1})$ and second-order
  $H_\tau(X_n \mid X_{n-1}, X_{n-2})$ conditional entropies to quantify the
  exact fraction of non-Markovian memory at lag $\tau$.
- **Chapman–Kolmogorov (CK) tests**:
  - Macrostate transition probability predictions vs direct empirical
    estimation at multiples $n\tau$.
  - Full-network **Kullback–Leibler divergence**
    $D_{\mathrm{KL}}\big(\mathbf{S}(n\tau) \,\|\, \mathbf{S}(\tau)^n\big)$
    tracking error propagation across lag multiples (Text S1, Fig. S2).
- **Implied timescales (ITS)**: spectral relaxation times
  $t_k(\tau) = -\tau / \ln |\lambda_k(\tau)|$ across lag sweeps with
  uncertainty envelopes and plateau diagnostics.
- **Explicit failure reporting**: emit structured diagnostics (via `smonitor`)
  when connectivity is fragmented, detailed balance is strongly violated,
  memory $R_\tau$ exceeds tolerances, or sample counts are insufficient.

### Pillar 4 — Non-Markovian models and recrossing mitigation
When microscopic discretization or projection introduces persistent memory:
- **Core-set / milestoning transition networks**: build transition networks
  between core sets deep inside basins (holding the last visited core while
  in transition regions) to eliminate dividing-surface recrossing bias.
- **Hidden / Projected Markov Models (HMM)**: Baum–Welch / reversible
  projected Markov estimation for trajectories where observed discrete states
  carry memory from hidden slow degrees of freedom (e.g., `2d/hidden_slow_coordinate`).
- **Higher-order transition models**: explicit second-order transition tensors
  $P(X_n \mid X_{n-1}, X_{n-2})$ for memory-aware path analysis and direct
  $R_\tau$ estimation.
- **Generalized master equation (GME) memory-kernel diagnostics** (planned
  extension): extract discrete memory kernels from non-Markovian lag
  propagators.

### Pillar 5 — Kinetics and Transition Path Theory (TPT)
- **Mean escape / dwell times**: $\tau_\alpha = \Delta t / (1 - S_{\alpha\alpha})$
  and direct trajectory waiting-time distributions.
- **Exact Mean First-Passage Times (MFPT)**: solve the exact discrete MFPT
  linear system (and optional graph-transformation reduction) between any
  source distribution and target set.
- **Transition Path Theory (TPT)** (Metzner, Schütte & Vanden-Eijnden, 2009):
  forward and backward committors ($q^+, q^-$), reactive transition fluxes
  $f_{ij}$, net reactive fluxes $f^+_{ij} = \max(0, f_{ij} - f_{ji})$, total
  reactive rate $k_{AB}$ and $\mathrm{MFPT}_{AB}^{\text{TPT}}$, and greedy /
  exact **dominant pathway decomposition**.

---

## 4. Quantitative acceptance criteria and reference benchmarks

Every method in Metabasis must pass automated numerical qualification against
independent references before being considered ready:

| Reference benchmark | Source | Quantitative target |
| --- | --- | --- |
| **Synthetic 4–6 state discrete Markov chain** | Exact analytical matrix | Exact recovery of $\pi$, eigenvalues, ITS, MFPT, committors $q^\pm$, net reactive fluxes $f^+_{ij}$, and zero spurious boundary counts across split/gapped trajectories. |
| **Biased-start short trajectories** | `1d/asymmetric_double_well` | Reversible estimator recovers exact equilibrium $\pi$ within tolerance even when 90% of short runs start in one basin (where raw frame counting fails). |
| **Hierarchical 2D funnel (6 basins)** | Prada-Gracia et al. (2009) (`HierarchicalFunnel2D`) | SSD recovers the 6 canonical basins (`a–f`), free-energy dendrogram & temporal hierarchy $[S(\Delta t)]^m$ reveal the two super-basins $(a\cup b\cup c)$ and $(d\cup e\cup f)$, and $R_\tau$ / $D_{\mathrm{KL}}$ reproduce Text S1 behavior. |
| **Prinz 4-well hierarchical 1D landscape** | `1d/multiwell` | Recover 3 separated relaxation timescales and state-to-state MFPTs matching exact Pontryagin integrals (`reference_mfpt`). |
| **Hidden slow coordinate** | `2d/hidden_slow_coordinate` | Memory diagnostics ($R_\tau$, CK test) explicitly flag non-Markovianity on the misleading 1D projection; HMM / 2D network recovers the true slow timescale. |
| **Unimodal negative control** | `1d/harmonic_well` / `2d/harmonic_well` | SSD and PCCA+ detect a single basin without spurious splitting. |
| **External cross-validation** | Optional `deeptime` | Reversible MLE $\pi$, ITS, PCCA+ memberships, MFPT, and TPT net fluxes match `deeptime` within numerical solver tolerances on shared inputs. |
| **Biomolecular reference** | Alanine dipeptide $(\phi, \psi)$ | Reproduce 6 Ramachandran basins ($C_{7\text{eq}}, \alpha_R, C_5, \alpha', \alpha_L, C_{7\text{ax}}$), relative free energies, mean escape times, and free-energy/temporal dendrograms (Prada-Gracia et al., 2009 Figs. 3–5). |
