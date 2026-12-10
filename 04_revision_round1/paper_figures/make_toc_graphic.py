#!/usr/bin/env python
"""Table-of-contents graphic, 8 cm x 4 cm.

Left: the loop (generator, GP gate, oracle). Right: the measured running-best
bulk modulus of the MatterGen runs with the gate (ACC) and without it (BASE)
against the number of oracle calls, mean over five seeds, from the run files
in the code repository.

usage: python make_toc_graphic.py   (matinvent environment)
writes ../figures/toc/TOC_graphic.{png,tif,pdf}
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'analysis'))
import analyze_new_arms as A, rev_common as C
import pandas as pd

OUT = os.path.join(HERE, '..', 'figures', 'toc')
plt.rcParams.update({'font.family': 'Arial', 'font.size': 6.5, 'pdf.fonttype': 42, 'mathtext.fontset': 'dejavusans',
                     'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'xtick.major.size': 2.2, 'ytick.major.size': 2.2})
BLUE, GREY, EDGE = '#1f77b4', '#7f7f7f', '#333333'


def curves():
    per = pd.read_csv(C.OUT / 'new_arms_per_run.csv')
    runs = A.collect().assign(run=lambda d: d['dir'].map(os.path.basename)).set_index('run')
    out = {}
    for arm in ('ACC', 'BASE'):
        g = per[(per.target == 'bm') & (per.backbone == 'mg') & (per.arm == arm)]
        xs, ys = [], []
        for r in g.run:
            calls, rb = A.run_arrays(runs.loc[r])[:2]
            xs.append(calls); ys.append(np.nan_to_num(rb, nan=A.LIM['bm'][0]))
        out[arm] = (np.mean(xs, 0), np.mean(ys, 0), len(g))
    return out


def box(ax, x, y, w, h, fc, title, sub):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.01,rounding_size=0.06', fc=fc, ec=EDGE, lw=0.7))
    ax.text(x + w / 2, y + h * 0.63, title, ha='center', va='center', fontsize=6.3, fontweight='bold')
    ax.text(x + w / 2, y + h * 0.27, sub, ha='center', va='center', fontsize=5.3)


def main():
    cv = curves()
    fig = plt.figure(figsize=(8 / 2.54, 4 / 2.54))
    # --- left: the loop
    ax = fig.add_axes([0.0, 0.02, 0.475, 0.96]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    x0, w, h = 0.165, 0.82, 0.235
    ys = [0.74, 0.40, 0.06]
    box(ax, x0, ys[0], w, h, '#cdbfff', 'Crystal generator', 'fine-tuned by RL')
    box(ax, x0, ys[1], w, h, '#ffd9a8', 'Gaussian-process gate', 'on foundation-model embeddings')
    box(ax, x0, ys[2], w, h, '#ffc6c6', 'Property oracle', 'top 4 candidates only')
    for a, b in ((ys[0], ys[1] + h), (ys[1], ys[2] + h)):
        ax.add_patch(FancyArrowPatch((x0 + w / 2, a - 0.005), (x0 + w / 2, b + 0.005), arrowstyle='-|>', mutation_scale=6, lw=0.8, color=EDGE))
    # reward path: out of the oracle, up the left side, into the generator
    xl, GREEN = 0.075, '#2ca02c'
    ax.plot([x0 - 0.012, xl, xl], [ys[2] + h / 2, ys[2] + h / 2, ys[0] + h / 2], color=GREEN, lw=0.9, solid_capstyle='round')
    ax.add_patch(FancyArrowPatch((xl, ys[0] + h / 2), (x0 - 0.004, ys[0] + h / 2), arrowstyle='-|>', mutation_scale=6, lw=0.9, color=GREEN, shrinkA=0, shrinkB=0))
    ax.text(xl - 0.042, 0.5, 'reward', rotation=90, ha='center', va='center', fontsize=5.6, color=GREEN)
    # --- right: measured curves
    ax = fig.add_axes([0.605, 0.235, 0.375, 0.70])
    xa, ya, na = cv['ACC']; xb, yb, nb = cv['BASE']
    ax.plot(xb, yb, color=GREY, lw=1.0, ls='--', marker='s', ms=1.6, label='no gate')
    ax.plot(xa, ya, color=BLUE, lw=1.3, marker='o', ms=1.8, label='GP gate')
    ax.axhline(yb[-1], color=GREY, lw=0.5, ls=':')
    k = int(np.argmax(ya >= yb[-1]))
    ax.plot([xa[k]], [yb[-1]], marker='*', ms=6, color=BLUE, mec='white', mew=0.4, zorder=5)
    ax.annotate(f'{xb[-1] / xa[k]:.0f}$\\times$ fewer calls', xy=(xa[k], yb[-1]), xytext=(105, 163), fontsize=6.2,
                arrowprops=dict(arrowstyle='-', lw=0.5, color=EDGE))
    ax.set_xlabel('oracle calls', labelpad=1.5); ax.set_ylabel('best bulk modulus (GPa)', labelpad=2)
    ax.set_xlim(0, 335); ax.set_ylim(140, 335); ax.set_xticks([0, 100, 200, 300]); ax.set_yticks([150, 200, 250, 300])
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=5.8, loc='upper right', handlelength=1.8, borderaxespad=0.0, bbox_to_anchor=(1.02, 1.04))
    os.makedirs(OUT, exist_ok=True)
    for ext, kw in (('png', dict(dpi=600)), ('tif', dict(dpi=600, pil_kwargs={'compression': 'tiff_lzw'})), ('pdf', {})):
        fig.savefig(os.path.join(OUT, 'TOC_graphic.' + ext), **kw)
    print(f'ACC n={na}, BASE n={nb}; BASE final {yb[-1]:.0f} GPa at {xb[-1]:.0f} calls; gate reaches it at {xa[k]:.0f} calls ({xb[-1] / xa[k]:.1f}x)')


if __name__ == '__main__':
    main()
