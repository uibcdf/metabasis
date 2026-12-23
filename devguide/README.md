# Metabasis development guide

This directory defines the scientific scope, software architecture, objectives,
and implementation roadmap for **Metabasis**.

- **[Scientific plan](SCIENTIFIC_PLAN.md)**: graph-first philosophy, core
  mathematical abstractions, Markovian and non-Markovian methodology,
  functional requirements, and quantitative acceptance criteria.
- **[Architecture](ARCHITECTURE.md)**: Python package layout, Rust core design,
  MolSysSuite support-library integration (`smonitor`, `argdigest`, `depdigest`,
  `pyunitwizard`, `ackredit`), and provider–consumer contract with `LandscapeMT`.
- **[TransitionNetwork](TRANSITION_NETWORK.md)** defines how visits and
  transitions contribute to weights, how to split or extend a trajectory,
  how to label, group, remove and rank nodes, and why the Rust graph keeps
  node weights inline and builds the incoming index on demand.
- **[I/O and the h5mtb format](IO.md)** covers HDF5
  snapshots, [optional microstate tracking](IO.md#microstates-and-current-nodes),
  archived trajectories, partial reads and construction from files of
  integer IDs or labels. The [h5mtb 1.0 schema](H5MTB.md) specifies the
  datasets, compatibility rules and validation checks.
- **[Roadmap](ROADMAP.md)**: phased milestones from repository foundation to
  reproducing Prada-Gracia et al. (2009), MSM/TPT, non-Markovian extensions,
  and `LandscapeMT` Phase 2 integration.
