# matgen-BO

Reproduction code, data, and figures for *"Surrogate-Gated Generation and Foundation-Model
Embeddings for Bayesian Materials Design"* — three subsystems:
probabilistic **surrogates on pretrained atomistic embeddings** (GP / MTGP / DGP × MACE/ORB/UMA/SOAP), a **closed-loop generative discovery loop** (MatterGen / CrystalFlow / ADiT, GP-routed gate that ranks candidates by Expected Improvement with a similarity penalty), and an **ORB-PU synthesizability** classifier.

**Article:** S. M. A. A. Alvi, J. Janssen, D. Perez, D. Allaire and R. Arróyave, *Digital Discovery*, 2026, DOI [10.1039/d6dd00590j](https://doi.org/10.1039/d6dd00590j). The article cites release v1.2.0, DOI [10.5281/zenodo.25045797](https://doi.org/10.5281/zenodo.25045797).

**Archives:** code (this repo, every archived release, resolving to the latest one): DOI [10.5281/zenodo.21829873](https://doi.org/10.5281/zenodo.21829873) · model checkpoints (HuggingFace): DOI [10.57967/hf/9893](https://doi.org/10.57967/hf/9893)

## Layout
```
01_static_benchmark/   surrogate benchmark — elastic, dielectric, phonon-thermodynamics (DFPT + Pheasy)
02_closed_loop_bo/     discovery loop + oracles (heat capacity, bulk modulus)
03_synthesizability/   ORB-PU classifier (checkpoints on HuggingFace — see docs/EXTERNAL.md)
04_revision_round1/    controls on all three backbones, GP calibration, oracle-failure analysis, composition baselines (see its README)
shared/                common.py, plot_style.py, data_loaders.py
docs/                  EXTERNAL.md (Zenodo/HF), PROVENANCE.md, fetch_external.sh
archive/               verbatim copies of every source tree (completeness; not needed to reproduce)
REPRODUCE.md           which command regenerates each paper Figure/Table
```

## Install
```bash
conda env create -f environment.yml   # creates the `matinvent` env
conda activate matinvent
# (or: pip install -r requirements.txt)
```

## Reproduce
Everything needed to regenerate the figures is **in-tree**. Each generator resolves the
repo root from its own location and reads in-tree data — the verbatim mirrors under
`archive/<source-tree>/` or the curated trees under `0*/{data,results}/` — writing
freshly rendered figures to `0*/figures/regenerated/`. The paper-reference figures under
`0*/figures/rendered/` are never overwritten. The final-manuscript figure versions
(dispatched cost basis; corrected OOD flag) have dedicated generators under
`02_closed_loop_bo/figures/generators/dispatched_regen/` and
`03_synthesizability/figures/generators/oodfix_regen/`, verified pixel-identical to the
published figures (see REPRODUCE.md). No external downloads are required for figures,
with one exception: `make_synth_oodfix.py` needs the trained ORB-PU model and will
auto-download it (~139 MB) from the HuggingFace archive unless an in-tree copy or
`$MATGEN_BO_APU_MODEL` is provided.
```bash
conda activate matinvent
bash reproduce.sh          # regenerates figures for all three subsystems from in-tree data
# or per subsystem:
bash 01_static_benchmark/run.sh
```
See **REPRODUCE.md** for the Figure/Table → command map.

> **Self-contained:** the generators are path-portable — no machine-specific paths, no
> manual edits. They discover the repo root via `Path(__file__)` and read in-tree
> `archive/` data, so a fresh clone reproduces the figures as-is. `s13_s14_regen` also
> self-checks its reproduced R² values against the published numbers.

## External (full from-scratch rerun only)
Raw 79 GB phonon deposit (Zenodo `20196565`) and model checkpoints (HuggingFace `SheikhAhnaf/...`) are **not** needed to reproduce figures — see `docs/EXTERNAL.md` / `docs/fetch_external.sh`.

## License
MIT — see `LICENSE`.
