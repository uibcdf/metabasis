# Metabasis

**Metabasis** (*μετάβασις*, Greek for *transition*) is a Python/Rust library
for **graph-first transition networks** built from stochastic trajectories to
uncover metastable basins, kinetic hierarchies, memory effects, and transition
pathways on free-energy landscapes.

## Core philosophy

Classical Markov State Model (MSM) pipelines treat a transition graph as a
post-hoc visualization produced *after* clustering and spectral lumping.
**Metabasis** inverts that workflow:

1. **The transition network is the primary mathematical object** — a weighted,
   directed graph $G = (V, E, \mathbf{P}, \mathbf{S}(\Delta t))$ constructed
   directly from microscopic trajectory hops while strictly respecting
   trajectory boundaries and gaps.
2. **Markovianity is a testable hypothesis, not a built-in assumption** —
   topological basin discovery and free-energy disconnectivity rely on detailed
   balance rather than Markovianity, while dynamical propagation is explicitly
   tested for memory ($R_\tau$, Chapman–Kolmogorov $D_{\mathrm{KL}}$, implied
   timescales) and extended to non-Markovian regimes (core sets / milestoning,
   Hidden Markov Models, higher-order transition tensors).
3. **Domain-agnostic engine** — Metabasis operates on discrete/indexed state
   trajectories and transition graphs without knowing anything about molecular
   coordinates or file formats. In the **MolI / MolSysSuite** ecosystem,
   [LandscapeMT](https://git.uibcdf.org/MolI/landscapemt) consumes Metabasis as
   its transition-network and kinetics kernel, while Metabasis remains directly
   usable for statistical physics, stochastic processes, complex networks, and
   teaching.

## Primary scientific lineage

- Prada-Gracia D, Gómez-Gardeñes J, Echenique P, Falo F (2009).
  *Exploring the Free Energy Landscape: From Dynamics to Networks and Back.*
  **PLoS Computational Biology** 5(6): e1000415.
  [`doi:10.1371/journal.pcbi.1000415`](https://doi.org/10.1371/journal.pcbi.1000415)

## Development documentation

See [devguide/README.md](devguide/README.md) for the scientific plan,
initial architecture, objectives, and milestone roadmap.
