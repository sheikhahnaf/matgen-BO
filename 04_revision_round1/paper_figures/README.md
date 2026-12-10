# paper_figures

Scripts and sources for the figure files of the published article that are not written by the analysis scripts in `../analysis/`. Run everything in the `matinvent` environment.

| File | What it makes | Output |
|---|---|---|
| `make_toc_graphic.py` | Table-of-contents graphic (8 cm x 4 cm, 600 dpi). The curves are the measured running-best bulk modulus of the MatterGen runs with and without the gate, mean over five seeds. | `../figures/toc/TOC_graphic.{png,tif,pdf}` |
| `regen_hires.py` | The main-text figures whose first images were below 600 dpi at print size, re-run from the plotting scripts in `01_static_benchmark/` and `02_closed_loop_bo/` without touching their output folders. | `../figures/hires/<name>_900dpi.png` and `<name>.pdf` |
| `fig_closed_loop_pipeline.excalidraw` | Source scene of the closed-loop pipeline diagram (Fig. 2). | image in the article |

## Notes

**`regen_hires.py`.** Each call must run in a fresh process, because the plotting modules set matplotlib defaults on import:

```bash
REGEN_BACKEND=default python regen_hires.py curves
REGEN_BACKEND=default python regen_hires.py extras
REGEN_BACKEND=default python regen_hires.py learning
python regen_hires.py ablation
```

Besides the 900-dpi raster and the vector file, each figure is written at the scripts' own 300 dpi to `../figures/hires/check_300dpi/` (not tracked). For the six figures used in the article (`fig_bogen_surrogate_quality`, `fig_mg_ablation_value_cost_dispatched`, `fig_bogen_spacegroup_dist_cp`, `fig_bogen_spacegroup_dist_bm`, `fig_bogen_per_model_summary`, `fig5_learning_curve_R2`) these 300-dpi images are identical, pixel for pixel, to the images of the accepted manuscript. The first three calls give that identity only with the interactive default backend of the machine (macOS in our case); with `Agg` the text is placed a fraction of a pixel differently.

**Pipeline diagram.** The published image is the scene exported with Excalidraw 0.18.0 (export padding 10, scale 5) and cropped so that the internal title above the diagram and the line of settings below it are left out. The static-benchmark schematic (Fig. 1) is written by `../analysis/make_fig1_pipeline_schematic.py`.
