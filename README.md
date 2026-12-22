# Metabasis

**Metabasis** (*μετάβασις*, Greek for *transition*) is a Python/Rust library
for **graph-first transition networks** built from stochastic trajectories to
uncover metastable basins, kinetic hierarchies, free-energy disconnectivity,
coordinate-dependent diffusion, memory effects, and transition pathways on
free-energy landscapes.

## Core philosophy

Classical Markov State Model (MSM) pipelines start from dense/matrix workflows
and treat a transition graph as a post-hoc visualization produced *after*
spectral lumping. **Metabasis** inverts that workflow:

1. **The weighted directed graph is the primary mathematical object** —
   `TransitionNetwork` is stored natively as a sparse directed weighted graph
   $G = (V, E, \{P_i\}, \{P_{ij}\})$ following Prada-Gracia et al. (2009),
   never starting from dense matrices. Sparse matrices are exposed lazily only
   when spectral or linear-algebraic solvers require them.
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
