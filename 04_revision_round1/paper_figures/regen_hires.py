#!/usr/bin/env python
"""Re-run the plotting scripts of the code repository for the figures whose
images in the paper are below 600 dpi at print size, without touching the
repository's own output folders.

Every figure is written three times from the same matplotlib figure object:
  ../figures/hires/check_300dpi/<name>.png   at the scripts' own 300 dpi, to compare
                                       pixel by pixel with the image in the paper
  ../figures/hires/<name>.pdf                vector, for the journal's figure files
  ../figures/hires/<name>_900dpi.png         high-resolution raster

usage (matinvent environment), each call in a fresh process:
  REGEN_BACKEND=default python regen_hires.py curves
  REGEN_BACKEND=default python regen_hires.py extras
  REGEN_BACKEND=default python regen_hires.py learning
  python regen_hires.py ablation
The first three reproduce the 300-dpi images of the paper pixel for pixel only with the
interactive default backend of the machine (macOS here); the ablation script sets Agg itself.
"""
import importlib, os, sys
from pathlib import Path
import matplotlib
if os.environ.get('REGEN_BACKEND', 'Agg') != 'default':      # 'default' = whatever a plain `python script.py` picks
    matplotlib.use(os.environ.get('REGEN_BACKEND', 'Agg'))
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / 'archive').is_dir())
NEW = HERE.parent / 'figures' / 'hires'
(NEW / 'check_300dpi').mkdir(parents=True, exist_ok=True)


def save_all(fig, name, **kw):
    fig.savefig(NEW / 'check_300dpi' / f'{name}.png', dpi=300, **kw)
    fig.savefig(NEW / f'{name}.pdf', **kw)
    fig.savefig(NEW / f'{name}_900dpi.png', dpi=900, **kw)
    print('  wrote', name)


def run_module(gen_dir, module, call='main'):
    """import a generator with its save_figure redirected to save_all"""
    for m in ('plot_style', module, 'data_loaders'):
        sys.modules.pop(m, None)
    sys.path.insert(0, str(gen_dir))
    import plot_style
    def save_figure(fig, out_path):
        save_all(fig, Path(out_path).stem); plt.close(fig); return Path(out_path)
    plot_style.save_figure = save_figure
    plot_style.archive_to_legacy = lambda p: None
    mod = importlib.import_module(module)
    getattr(mod, call)()
    sys.path.remove(str(gen_dir))


def run_script(path):
    """execute a top-level script with its output folder and savefig redirected"""
    src = open(path).read()
    orig = matplotlib.figure.Figure.savefig
    done = set()
    def savefig(self, fname, *a, **kw):
        name = Path(str(fname)).stem
        if name not in done:
            done.add(name)
            kw.pop('dpi', None)
            for f, extra in ((NEW / 'check_300dpi' / f'{name}.png', dict(dpi=300)), (NEW / f'{name}.pdf', {}),
                             (NEW / f'{name}_900dpi.png', dict(dpi=900))):
                orig(self, f, *a, **dict(kw, **extra))
            print('  wrote', name)
    matplotlib.figure.Figure.savefig = savefig
    try:
        exec(compile(src, str(path), 'exec'), {'__file__': str(path), '__name__': '__main__'})
    finally:
        matplotlib.figure.Figure.savefig = orig


if __name__ == '__main__':
    which = sys.argv[1:] or ['curves', 'extras', 'learning', 'ablation']
    g02 = REPO / '02_closed_loop_bo' / 'figures' / 'generators'
    g01 = REPO / '01_static_benchmark' / 'figures' / 'generators'
    if 'curves' in which: run_module(g02, 'closed_loop_curves')
    if 'extras' in which: run_module(g02, 'closed_loop_extras')
    if 'learning' in which: run_module(g01, 'learning_curves')
    if 'ablation' in which: run_script(g02 / 'dispatched_regen' / 'make_value_cost_dispatched.py')
