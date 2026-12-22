# Metabasis contributor instructions

## Ecosystem and governance context

Metabasis is an incubating general-purpose transition-network library developed
within the **MolI** workspace as a standalone computational engine consumed by
`LandscapeMT` (and prospectively other MolSysSuite components).

Before prospective formal admission into `uibcdf/molsyssuite`, follow the
shared MolSysSuite engineering standards:

- Write all repository code, documentation, notebooks, tests, commit messages,
  and Forgejo issues in **English**.
- Keep Metabasis strictly **molecule-agnostic** (zero dependency on `molsysmt`
  or molecular coordinate formats); molecular feature extraction and
  `structure_indices` traceability belong to consumers such as `LandscapeMT`.
- When introducing compiled Rust extensions (`setuptools-rust` + `PyO3`),
  explicitly set `debug = false` in `pyproject.toml` so editable and production
  builds compile with optimizations enabled (see `MolI/MolI#108`).
- Integrate MolSysSuite support libraries (`smonitor`, `argdigest`,
  `depdigest`, `pyunitwizard`, optional `ackredit`) from the initial Python
  package foundation.

## Local development

In the MolI workspace, develop Metabasis with Python 3.14 in the
`MolI_dev@3.14` Conda environment:

```bash
conda activate MolI_dev@3.14
```

Read [devguide/README.md](devguide/README.md) for the scientific plan,
architecture, and milestone roadmap.
