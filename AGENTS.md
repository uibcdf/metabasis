# Metabasis contributor instructions

## Mandatory MolSysSuite instructions

Read and follow `MOLSYSSUITE_GUIDE.md` before working in this repository.

Within their stated scope, its common rules take precedence over this file
and any nested `AGENTS.md`. Local instructions may refine them; deviations
require the documented policy exception process.

The synchronized guide is owned by `uibcdf/molsyssuite`. It includes the
[reusable-tool ownership rules](MOLSYSSUITE_GUIDE.md#modular-reusable-tools)
and [working-instruction rules](MOLSYSSUITE_GUIDE.md#durable-working-instructions).
For work under `devguide/`, also read `devguide/AGENTS.md` and its local
reporting protocol. Keep repository-specific instructions below.

## Ecosystem and governance context

Metabasis is a primary scientific component of MolSysSuite in active
incubation. It owns transition networks on discrete trajectories. LandscapeMT
owns the molecular workflow and review of the proposed integration.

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

## Coordination

Follow the [MolI Git operations guide](https://git.uibcdf.org/MolI/MolI-git/src/branch/main/MOLI_GIT_GUIDE.md)
for the current tracker and push destination. The [component review](https://git.uibcdf.org/MolI/metabasis/issues/1)
tracks adoption of [MolSysSuite guidance](MOLSYSSUITE_GUIDE.md).
Use `python devtools/devguide_index.py --check` to validate report indexes.
