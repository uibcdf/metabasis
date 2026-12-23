# Metabasis scientific plan

## 1. Mission and scientific objectives

**Metabasis** (*μετάβασις*, transition) provides a rigorous, high-performance
framework for studying the topology, thermodynamics, diffusion, memory
structure, and kinetics of dynamical systems by mapping stochastic trajectories
onto **weighted, directed transition networks** and operating directly on the
graph.

Its primary objectives are:

1. **Graph-first representation**: make the sparse weighted directed graph
   (`TransitionNetwork`) the primary mathematical and computational object from
   the outset—never starting from dense matrices—exposing algebraic sparse-matrix
   views only when spectral or linear-system solvers need them.
2. **Unify the major graph-based free-energy landscape schools** on that shared
   network substrate:
   - Conformational Markov Networks (CMN), **Stochastic Steepest Descent
     (SSD)** and free-energy and temporal basin hierarchies
     (Prada-Gracia et al., 2009). A [research draft](drafts/ssd-successor/ssd-successor.pdf)
     investigates a successor for arbitrary graphs.
   - **Disconnectivity graphs** (nodal percolation and equilibrium max-flow /
     min-cut), **cut-based free-energy profiles (cFEP)**, and
     **coordinate-dependent diffusion $D(x)$ / natural coordinates / diffusive
     optimality tests** (Becker & Karplus; Wales; Krivov & Karplus; Rao &
     Caflisch).
   - **Spectral MSM, PCCA+, exact MFPT, Transition Path Theory (TPT)**,
     continuous-time master-equation **`RateNetwork`** views, non-Markovian
     **core sets / milestoning / HMM**, and multi-ensemble **dTRAM / TRAM**
     (Noé, Prinz, Chodera, Vanden-Eijnden, Wu).
3. **Test each dynamical assumption separately**. A stationary process may
   have directed currents. Detailed balance constrains pair fluxes. Neither
   condition establishes Markovianity. Compare propagated probabilities and
   path observables with independent data at the lags used for inference.
4. **Stay strictly molecule-agnostic yet self-sufficient for numeric time
   series**: include generic numeric **TICA / VAMP** and clustering alongside
   regular-grid and core-set discretization, without importing `molsysmt` or
   molecular file formats.
5. **Deliver modern interactive visualization** (D3.js / web widgets for
   exploring networks, disconnectivity graphs, dendrograms, and reactive
   fluxes in Jupyter and the browser) alongside publication-grade `matplotlib`
   figures.

---

## 2. Core mathematical objects

### 2.1 Discrete-time `TransitionNetwork` (primary object)

The [TransitionNetwork design](TRANSITION_NETWORK.md) specifies how to build
the graph from microstate IDs or labels sampled at a common interval
$\Delta t$ or from individual visits and transitions.

$$G(\Delta t) = \big(V, E, \{w_i\}_{i\in V}, \{w_{i\to j}\}_{(i\to j)\in E}\big).$$

- **Edges** count ordered pairs of consecutive states within continuous
  segments, including self-loops. Each transition increments its source
  weight once. The final frame of a segment contributes no automatic visit.
- **Nodes** have weight $w_i=s_i+v_i$, where $s_i=\sum_j w_{i\to j}$ is the
  outgoing strength and $v_i$ counts explicit visits without transitions.
  A destination-only node can have zero weight. For trajectory data alone,
  $M$ valid frames in $R$ nonempty segments give
  $\sum_i w_i=\sum_i s_i=M-R$.
- **Empirical probabilities** use the destination-first subscript convention
  of Prada-Gracia et al. (2009). For $W_V=\sum_i w_i>0$, the empirical node
  distribution is $P_i^{\mathrm{obs}}=w_i/W_V$. For $s_i>0$, the transition
  probability is $P_{ji}^{\mathrm{obs}}=w_{i\to j}/s_i$. Explicit visits
  affect the node distribution alone.
- **Stationarity, detailed balance and Markovianity** are separate modeling
  questions. Raw counts preserve both directions independently. A reversible
  model with stationary probabilities $\pi$ satisfies
  $P_{ji}\pi_i=P_{ij}\pi_j$. Empirical occupancies may differ from $\pi$.
- **Planned algebraic views** use column-stochastic $\mathbf{S}$ as in
  Prada-Gracia Eq. 1, or row-stochastic $\mathbf{T}=\mathbf{S}^\top$,
  once a transition law has been specified for every retained state.

In the biomolecular setting (e.g. via `LandscapeMT`), a microscopic
`TransitionNetwork` over conformational cells or microstates is a
**Conformational Markov Network (CMN)** (Prada-Gracia et al., *PLoS Comput
Biol* 2009, `doi:10.1371/journal.pcbi.1000415`).

### 2.2 Continuous-time `RateNetwork` (sister kinetic view)
For coarse-grained kinetic master equations (Prada-Gracia Eq. 6),
continuous-time Markov chains, and Kinetic Transition Networks (Wales),
the proposed `RateNetwork` is a directed weighted graph whose
off-diagonal edges $(u \to v, u \neq v)$ carry transition rate constants
$k_{u \to v} \ge 0$ (in physical $\text{time}^{-1}$ units via `PyUnitWizard`,
or reduced units):

$$\frac{d P_\alpha(t)}{dt} = -\sum_{\beta \neq \alpha} k_{\beta\alpha} P_\alpha(t) + \sum_{\beta \neq \alpha} k_{\alpha\beta} P_\beta(t).$$

For the planned `to_rate_network()` conversion, distinguish a physical
generator from the auxiliary walk used for basin discovery. In row
convention $L_*=(T-I)/\Delta t$ defines a generator, but generally
$\exp(\Delta t L_*)\ne T$. A physical interpretation requires justifying
the small-step approximation or fitting a valid continuous-time model.
The planned `RateNetwork.from_rates(...)` accepts externally supplied rates.

---

## 3. Core scientific capabilities

### Pillar 1 — Numeric projection, discretization, and graph construction
- **Temporal dimensionality reduction** on generic numeric time series (no
  molecular dependencies): **TICA** (Time-lagged Independent Component
  Analysis) and **VAMP** (variational approach for Markov processes) with
  strict boundary-safe lagged covariances.
- **Discretization and generic clustering**:
  - Uniform $d$-dimensional regular cell/grid binning with optional per-axis
    periodicity (e.g., $[-\pi, \pi)$ angular coordinates).
  - Generic clustering on numeric arrays: *k-means* / mini-batch *k-means*,
    *regular-space clustering*, *k-centers*, and *density-peak clustering*.
  - Acceptance of pre-discretized trajectories of integer state IDs, string
    labels or both, with a common state assignment across trajectories.
- **Boundary- and gap-safe graph construction**: count lagged hops
  $(x_t \to x_{t+\tau})$ strictly within continuous segments (never across
  trajectory boundaries, restarts, or `-1` gaps), extract the maximal
  strongly connected component (Tarjan's algorithm), and report discarded nodes
  and sample coverage explicitly.
- **Estimators**: direct empirical edge weights, reversible Maximum Likelihood
  Estimator (MLE) enforcing detailed balance $P_{ji}\pi_i = P_{ij}\pi_j$,
  biased-start / Koopman-compatible stationary recovery, and trajectory/block
  jackknife + Bayesian Dirichlet uncertainty estimation.

### Pillar 2 — Basin discovery and hierarchies on the graph

- **Classic SSD**. Reproduce steps (i)–(iii) of
  [Prada-Gracia et al. (2009)](https://doi.org/10.1371/journal.pcbi.1000415).
  From $l$, try destinations $m\ne l$ in decreasing order of $P_{ml}$,
  sampling randomly among ties. Follow an edge when $P_{ml}>P_{lm}$.
  Apply the original $2D$ rejection rule on a $D$-dimensional grid.
  Record the random seed and distinguish the cost of preparing ranked
  neighbors from the $O(2DN)$ bound on candidate trials for $N$ nodes.
- **Research on a successor**. The [working draft](drafts/ssd-successor/ssd-successor.pdf)
  uses source-first rows, $T_{ij}=P_{ji}$ in this plan. Its central question
  is which regions lose memory of their starting point before they empty.
  - Fix a physical observation time and distinguish it from the sampling
    interval and any auxiliary random-walk stopping time.
  - Compare cores proposed by graph traversal, rooted forests, return
    probabilities and community methods. Score persistence and information
    lost by grouping at the same lag. Check sensitivity to sampling,
    discretization and the treatment of rare states.
  - Test internal mixing among survivors and the probability of exit from
    several interior starts. Check commitment and rapid returns for boundary
    states on independent trajectories. Report tolerances, coverage,
    uncertainty and competing assignments. A scale can remain unresolved.
  - Choose the simplest kinetically supported description within a declared
    predictive loss budget. Keep reference labels hidden during selection.
    The draft gives exact examples and a validation proposal. The choice of
    discovery algorithm remains open.
- **Flux-preserving coarse-grained networks**: lump any basin partition
  $\{\alpha\}$ directly on the graph (Prada-Gracia Eqs. 4–5):
  $$P_\alpha = \sum_{i \in \alpha} P_i, \qquad P_{\beta\alpha} = \frac{\sum_{i \in \alpha}\sum_{j \in \beta} P_{ji} P_i}{\sum_{i \in \alpha} P_i},$$
  where $P_i$ is the stationary mass and $P_\alpha>0$. This preserves
  stationary pair fluxes and any detailed balance of the original law.
  The grouped process can still have memory. Grouping raw transition
  counts is a separate operation when fitted and observed fluxes differ.
- **Free-energy disconnectivity graphs (two complementary modes)**:
  1. *Nodal percolation dendrogram* (Prada-Gracia 2009): bottom-up node
     activation by $F_i / k_B T = \ln P_w - \ln P_i$ via Hoshen–Kopelman /
     Union–Find.
  2. *Equilibrium min-cut disconnectivity graph* (Krivov & Karplus, 2002,
     2004; Becker & Karplus, 1997; Wales et al., 1998): hierarchical
     **Gomory–Hu tree / max-flow min-cut** partitioning of a reversible flux
     graph with capacities $c_{ij}=P_{ji}\pi_i=P_{ij}\pi_j$. Specify the
     lag, ensemble and reference flux before interpreting a cut as a barrier.
- **Temporal basin hierarchy**. Reproduce SSD on propagated networks
  $[\mathbf{S}(\Delta t)]^m$ (Prada-Gracia 2009 Figs. 2B and 5). Compare
  directly observed pairs at $m\Delta t$ and follow membership overlaps
  across resolutions. Preserve evidence of reassignment when partitions
  do not nest.
- **Spectral metastability (PCCA+)**: fuzzy and crisp metastable macrostates
  for direct comparison against SSD and min-cut partitions.

### Pillar 3 — Cut-based free-energy profiles (cFEP) and coordinate-dependent diffusion (Krivov & Caflisch)
- **Cut-based Free Energy Profiles (cFEP)** (Krivov & Karplus, 2006, 2008; Rao
  & Caflisch):
  order nodes along a progress coordinate (partition-function coordinate
  $Z_A(x) = \sum_{i \le x} Z_i$, committor $q^+$, MFPT to a reference node, or
  any user collective variable) and evaluate the exact cut partition function
  on the equilibrium flux graph:
  $$Z_{\text{cut}}(x) = \frac{1}{2} \sum_{i \in A,\, j \in B} n_{ij}, \qquad F_{\text{cut}}(x) = -k_B T \ln Z_{\text{cut}}(x),$$
  delivering reparameterization-invariant barrier heights and exposing hidden
  traps / parallel pathways that standard histograms obscure.
- **Generalized cut profiles $Z_{C,\alpha}(x)$ and position-dependent diffusion
  $D(x)$** (Krivov, *PLoS Comput Biol* 2010; *JCTC* 2013; *JPCB* 2018):
  - Evaluate $Z_{C,1}(x)$ (cFEP) and $Z_{C,-1}(x)$ directly from projected
    trajectories to extract exact **position-dependent diffusivity $D(x)$**.
  - Compute the **natural reaction coordinate** $\tilde{x}(x)$ along which
    diffusion is uniform ($D(\tilde{x}) = 1$).
  - **Diffusive optimality / subdiffusion diagnostic**: test how $Z_{C,1}(x)$
    scales with lag $\Delta t$ ($\propto \Delta t^{-1/2}$ for ideal 1D Markov
    diffusion vs anomalous scaling under orthogonal memory), directly
    qualifying whether a 1D reaction coordinate is kinetically faithful.

### Pillar 4 — Memory validation and non-Markovian models
- **Memory at one history length**. For three labels $U,V,W$ spaced by
  $t_m=m\Delta t$ within a segment, compute the [Park–Pande statistic](https://doi.org/10.1063/1.2166393)
  $R_{t_m}=I(U;W\mid V)/H(W\mid V)$ when the denominator is positive.
- **Chapman–Kolmogorov (CK) tests**. Compare measured and propagated
  conditional laws using the stationary average of the source-specific
  KL divergences ([Text S1](https://doi.org/10.1371/journal.pcbi.1000415.s001)).
  Report positive test events assigned zero probability.
- **Path validation**. Check survival and first hits directly on held-out
  segments. In the four-sign example in [Section 4 of the draft](drafts/ssd-successor/ssd-successor.pdf),
  both diagnostics vanish at every lag but the true three-step survival
  probability is $5/32$ and the one-step model predicts $1/8$.
- **Implied timescales (ITS)** across lag sweeps with uncertainty bands.
- **Non-Markovian models**:
  - **Core-set / milestoning** transition networks eliminating dividing-surface
    recrossing bias.
  - **Hidden / Projected Markov Models (HMM)** for projection-induced memory
    (e.g., `2d/hidden_slow_coordinate`).
  - **Second-order transition tensors** $P(X_n \mid X_{n-1}, X_{n-2})$ and
    planned generalized master equation (GME) memory-kernel diagnostics.

### Pillar 5 — Kinetics, Transition Path Theory (TPT), and multi-ensemble reweighting (dTRAM / TRAM)
- **Escape and first passage**. For stationary recurrent episodes with
  positive exit flux, $\Delta t/(1-P_{\alpha\alpha})$ is the mean duration
  from entry at the sampling resolution. Also report time remaining from
  a random occupied frame and lifetime from a quasi-stationary start when
  applicable. Specify the starting law and target for each mean first
  passage time (MFPT). Check discrete and continuous solvers and graph
  reductions against exact examples.
- **Transition Path Theory (TPT)** (Metzner, Schütte & Vanden-Eijnden, 2009):
  forward/backward committors ($q^+, q^-$), reactive fluxes $f_{ij}$, net
  reactive fluxes $f^+_{ij}$, total reactive rate $k_{AB}$ and
  $\mathrm{MFPT}_{AB}^{\text{TPT}}$, and dominant pathway decomposition.
- **Multi-ensemble transition networks — dTRAM and TRAM** (Wu et al., *JCP*
  2014; Wu, Paul, Wehmeyer & Noé, *PNAS* 2016):
  - **dTRAM**: discrete-state multi-ensemble transition-network MLE from
    state-level counts $\{C^{(k)}_{ij}\}$ and reduced bias energies
    $\{f^{(k)}_i\}$.
  - **[TRAM](https://pubmed.ncbi.nlm.nih.gov/27226302/)** fits discrete
    trajectories with per-frame reduced bias potentials $b^{(k)}(x_t)$.
    Assess thermodynamic overlap and kinetic support separately. Report
    which rates the transition data in each ensemble constrain.

### Pillar 6 — Static and interactive visualization
- **Publication static plots** (`matplotlib`): disconnectivity graphs,
  free-energy & temporal dendrograms, cFEP and $D(x)$ profiles, implied
  timescales, CK/KL curves, and 2D basin maps.
- **Interactive web/Jupyter visualizations** (`D3.js` / `anywidget` /
  Cytoscape.js / Plotly): force-directed and coordinate-pinned interactive
  `TransitionNetwork` explorers, zoomable disconnectivity graphs with hoverable
  barrier heights, animated probability/TPT reactive fluxes, and clean JSON
  scene export ready to link nodes to 3D structures in `MolSysViewer` via
  `LandscapeMT`.

---

## 4. Quantitative acceptance criteria and reference benchmarks

For exact inputs, compare against the analytical result within numerical
tolerance. For sampled trajectories, specify the resolution, error metrics
and uncertainty procedure before examining reference labels. Measure bias,
interval coverage and the fraction of runs with insufficient evidence.

| Reference benchmark | Source | Quantitative target |
| --- | --- | --- |
| **Synthetic 4–6 state discrete Markov chain** | Exact analytical graph | Recover $\pi$, eigenvalues, ITS, MFPT, committors $q^\pm$, net reactive fluxes $f^+_{ij}$, cut capacities and cFEP. Verify zero spurious counts across gaps and independent segments. |
| **Basin discovery controls** | [Draft, Appendices A–G](drafts/ssd-successor/ssd-successor.pdf) | Recover the two flat pairs at lags with rapid internal mixing and rare escape. Check the three escape times, hidden slow motion, survival error and invariance under neutral subdivision. |
| **Biased-start short trajectories** | `1d/asymmetric_double_well` | Measure the error in $\pi$ when 90% of starts lie in one basin. Vary run length and transition coverage. |
| **High-barrier umbrella multi-ensemble** | `1d/asymmetric_double_well` ($14\,RT$ barrier) | Compare dTRAM / TRAM estimates of $P_{\text{on}}$ and $\Delta F$ with the reference. Test rate estimates with and without adequate unbiased transition data. |
| **Hierarchical 2D funnel (6 basins)** | Prada-Gracia et al. (2009) (`HierarchicalFunnel2D`) | Reproduce the six classic SSD basins (`a–f`), their two larger families, the free-energy and temporal hierarchies and the Text S1 diagnostics. Compare the independently selected partitions against this reference and measured kinetics. |
| **Prinz 4-well hierarchical 1D landscape** | `1d/multiwell` | Resolve three separated timescales. Compare MFPTs with Pontryagin `reference_mfpt` and measure cFEP and $D(x)$ errors. |
| **Hidden slow coordinate** | `2d/hidden_slow_coordinate` | Compare PCA, TICA, HMM and 2D estimates with the reference relaxation time. Test memory and diffusive scaling on the projection. Include a control where the projected labels are Markovian despite loss of a slow mode. |
| **Unimodal negative control** | `1d/harmonic_well` / `2d/harmonic_well` | Measure spurious splits at the chosen resolution. Check the one-basin alternative before fixing the number of groups for spectral comparisons. Compare $D(x)$ with $k_B T/(m\gamma)$. |
| **External cross-validation** | Optional `deeptime` | Reversible MLE $\pi$, TICA, ITS, PCCA+, MFPT, TPT net fluxes, and TRAM match `deeptime` within numerical solver tolerances on shared inputs. |
| **Biomolecular reference** | Alanine dipeptide $(\phi, \psi)$ | Reproduce 6 Ramachandran basins ($C_{7\text{eq}}, \alpha_R, C_5, \alpha', \alpha_L, C_{7\text{ax}}$), relative free energies, escape times, and free-energy/temporal dendrograms (Prada-Gracia et al., 2009 Figs. 3–5). |
