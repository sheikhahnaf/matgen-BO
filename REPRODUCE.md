# Reproduce — paper artifact → command

All inputs are in-tree (no external downloads). Activate the env first:
`conda activate matinvent`. Generators live in `0*/figures/generators/`; each resolves the
repo root from its own location and reads the verbatim data mirror under
`archive/<source-tree>/` (the figure-driving CSVs are also mirrored in `0*/data/` for
browsing), and writes freshly rendered output to `0*/figures/regenerated/`. The
paper-reference figures in `0*/figures/rendered/` are left untouched. Note: the paper's
final phonon panels come from the `refresh_style_regen/` generators (DFPT data); the main
`fig2_bar_charts.py` phonon panel reproduces the earlier phonon-dielectric analysis.

## Static benchmark (§3.2–3.4)
| Paper artifact | Generator | Inputs (in-tree) |
|---|---|---|
| Fig 12 (bar R², 3 datasets) | `01_static_benchmark/figures/generators/fig2_bar_charts.py` | `01_static_benchmark/data/{analysis_v3*,arm_*}` |
| Fig 13 / S6 (R² heatmaps) | `.../generators/heatmap_pca_replotter.py` | same |
| Fig 14 (property difficulty) | `.../generators/difficulty_radar.py` | same |
| S7 (PCA sensitivity), S8 (radar) | `.../generators/{heatmap_pca_replotter,difficulty_radar}.py` | same |
| S9/S10 (learning curves) | `.../generators/learning_curves.py` | `.../data/*/combined/data/learning_curves_orb.csv` |
| S12/S13 (cross-dataset / cross-surrogate) | `.../generators/s13_s14_regen/regen_s13_s14.py` | `.../data/{analysis_v3*,arm_a_dfpt}` |
| Tables 3–5 (best configs) | derive from `.../data/*/aggregated_results.csv` (n_train=500) | in-tree CSVs |
| Phonon-style refresh figs | `.../generators/refresh_style_regen/*.py` | `.../data/arm_a_dfpt` |

## Closed-loop BO (§3.1)
| Paper artifact | Generator | Inputs |
|---|---|---|
| Closed-loop discovery curves | `02_closed_loop_bo/figures/generators/closed_loop_curves.py` | `02_closed_loop_bo/results/results-paper-v4/.../long_term_memory.csv` |
| Oracle-savings / per-cycle | `.../generators/oracle_savings.py`, `closed_loop_extras.py` | same + `02_closed_loop_bo/data/hcap_data/bm/*.parquet` |

## Synthesizability (§2.7)
| Paper artifact | Generator | Inputs |
|---|---|---|
| Fig 11 (per-backbone/policy synth + A-PU vs CGNF) | `03_synthesizability/figures/generators/plot_synth_compare.py` | `03_synthesizability/results/` (metrics/leaderboard/scores) |
| Table S4/S5 (Optuna leaderboard, CGNF vs ORB-PU) | derive from `03_synthesizability/results/` CSVs | in-tree |

## Final manuscript figures (dispatched cost basis + corrected OOD flag)

These generators produce the exact figures in the submitted manuscript, verified
**pixel-identical** against the paper's committed PNGs on 2026-08-06. They run as part
of `run.sh` in each subsystem.

| Paper artifact | Generator | Inputs |
|---|---|---|
| Fig 3 (discovery vs cost, 3 backbones), Fig 5 (MatterGen ablation) | `02_closed_loop_bo/figures/generators/dispatched_regen/make_value_cost_dispatched.py` | `02_closed_loop_bo/results/results-paper-v4/` (long_term_memory.csv, metrics.csv, gate logs) |
| SI Fig S1 (per-cycle curves, corrected mapping) | `.../dispatched_regen/make_si_curves_corrected.py` | same |
| SI Figs S2, S3, S5 (dispatched oracle-call schedules + endpoint comet) | `.../dispatched_regen/make_si_oracle_dispatched.py` | same |
| Fig 10 (per-backbone synth, corrected OOD) + SI Fig S18 (A-PU vs CGNF scatter) | `03_synthesizability/figures/generators/oodfix_regen/make_synth_oodfix.py` | `03_synthesizability/results/generated_scores/scores.csv` + trained ORB-PU model (in-tree copy, `$MATGEN_BO_APU_MODEL`, or auto-download from the HuggingFace archive `SheikhAhnaf/apu-synthesizability-checkpoints`, DOI 10.57967/hf/9893) |

Outputs land in `figures/regenerated/{dispatched_regen,oodfix_regen}/`; the committed
reference copies in `figures/rendered/` are never overwritten.

## Revision controls, calibration and the published figure files (`04_revision_round1/`)

Figure, table and section numbers are those of the published article (Digital Discovery, DOI 10.1039/d6dd00590j) and its
Supplementary Information. All scripts read tracked files only and write to `04_revision_round1/analysis/out/` and
`04_revision_round1/figures/`; run them from `04_revision_round1/analysis/` in the order given.

| Paper artifact | Command | Inputs (in-tree) |
|---|---|---|
| Fig. 6 (selection policies on the three backbones), SI Tables S12 and S13 | `analyze_new_arms.py`, then `analyze_value_cost.py` | `04_revision_round1/closed_loop/results/` and the published runs under `02_closed_loop_bo/` |
| Pooled tests of the controls against the gate (Section 3.1.5, SI Section S13) | `analyze_arm_tests.py` (after `analyze_new_arms.py`) | `analysis/out/new_arms_per_run.csv`, `closed_loop/results/` |
| SI Section S10 (failures of the heat-capacity oracle) | `analyze_oracle_failures.py` | `candidate_table/out/published/` |
| SI Section S11, Fig. S21, Tables S10 and S11 (calibration of the GP uncertainty) | `analyze_calibration.py` | `calibration/out/`, `02_closed_loop_bo/` step-ahead predictions |
| SI Section S12 (selection rule of the gate) | `reconstruct_gate_picks.py` | `candidate_table/out/published/`, `closed_loop/gate_memory/` |
| SI Section S14, Table S14 (composition-only baselines) | `analyze_composition_baselines.py` | `candidate_table/out/published/` |
| Fig. 1 (static-benchmark schematic) | `make_fig1_pipeline_schematic.py` | none |
| Fig. 2 (closed-loop pipeline diagram) | source scene `04_revision_round1/paper_figures/fig_closed_loop_pipeline.excalidraw` | none |
| Table-of-contents graphic | `04_revision_round1/paper_figures/make_toc_graphic.py` | `analysis/out/new_arms_per_run.csv`, run files |
| Figs 4, 5, 7, 8, 9 and 14 at 900 dpi and as vector files | `04_revision_round1/paper_figures/regen_hires.py` (see its README) | as for the original generators |

The Pheasy rows of the static calibration need the per-sample predictions `calibration/out/pheasy/**/calib_preds_*.csv.gz`,
which are archived with the checkpoints on Hugging Face (`revision_round1/calibration_pheasy/`) because of their size; without
them `analyze_calibration.py` reports the elastic, dielectric and DFPT datasets only. The new closed-loop arms themselves are
launched with `04_revision_round1/closed_loop/submit_rev1.sh` (see `04_revision_round1/README.md`).
