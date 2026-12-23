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
- **[In search of a successor to SSD](drafts/ssd-successor/ssd-successor.pdf)**
  ([LaTeX source](drafts/ssd-successor/ssd-successor.tex), working draft 4.1)
  asks which regions mix internally before they empty at a given physical
  resolution. It compares graph-based discovery methods, distinguishes three
  escape times and tests what predictive compression can preserve. Part V
  proposes how to test candidate basins on independent trajectories.
  The complete Spanish edition is available as a
  [PDF](drafts/ssd-successor/ssd-successor-es.pdf) and
  [LaTeX source](drafts/ssd-successor/ssd-successor-es.tex).
- **[I/O and the h5mtb format](IO.md)** covers HDF5
  snapshots, [optional microstate tracking](IO.md#microstates-and-current-nodes),
  archived trajectories, partial reads and construction from files of
  integer IDs or labels. The [h5mtb 1.0 schema](H5MTB.md) specifies the
  datasets, compatibility rules and validation checks.
- **[Roadmap](ROADMAP.md)**: phased milestones from repository foundation to
  reproducing Prada-Gracia et al. (2009), MSM/TPT, non-Markovian extensions,
  and `LandscapeMT` Phase 2 integration.

## Reviewing the SSD research draft

Start with the flat four-state landscape in Section 5. Section 4 shows how
two memory diagnostics can miss an error in survival. Section 19 explains
why demanding zero predictive loss can prevent a time-dependent hierarchy.
Sections 30–35 turn these examples into experiments for
[Milestone 2](ROADMAP.md). The proposed successor is still under study.

To rebuild the PDF from the repository root, use pdfLaTeX with PGF/TikZ
and Latin Modern. The source contains the figures and bibliography.

```bash
cd devguide/drafts/ssd-successor
mkdir -p build
pdflatex -halt-on-error -output-directory=build ssd-successor.tex
pdflatex -halt-on-error -output-directory=build ssd-successor.tex
```

For the Spanish edition, use `ssd-successor-es.tex` in both passes with
Spanish support for Babel and Spanish hyphenation patterns installed.
Both editions use the same section and equation numbers, examples and
Python listings.

Check the log and page references, then copy the matching PDF from `build/`
next to its source when publishing a revision. To reproduce the numerical
checks, run the Python listings in each of Appendices A–G in order, using a
fresh interpreter per appendix. They use only the standard library.
