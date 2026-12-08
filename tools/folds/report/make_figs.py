"""Figures of the 2026-11-29 subject-cv report and slides, from tools/folds/results (collect.py) and tools/folds/fixed_split.json.

  fig_ranks.png   Figure A: K-fold rank grid (models x settings), single-hue blue, rank 1 darkest, rank and score in each cell
  fig_slopes.png  Figure B: fixed split -> K-fold score per model, small multiples per dataset; dDTF-GL+ / dDTF-GL highlighted

usage: python make_figs.py <repo> <out dir>
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO, OUT = sys.argv[1:3]
sys.path.insert(0, os.path.join(REPO, 'tools/folds'))
from summary_tables import DATASETS, MLABEL, MODELS, SHORT, Tables, best_setting, head, na  # noqa: E402

t = Tables(os.path.join(REPO, 'tools/folds/results'))
fixed = json.load(open(os.path.join(REPO, 'tools/folds/fixed_split.json')))['scores']
INK, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#ffffff'
BLUE, ORANGE, GREY = '#2a78d6', '#eb6834', '#b9b8b2'
AQUA, YELLOW, MAGENTA = '#1baf7a', '#eda100', '#e87ba4'      # categorical slots 3-5 (dataviz palette; validated with slots 1-2)
DCOL = {'ddtf-gl-plus': BLUE, 'ddtf-gl': ORANGE, 'ddtf-gl-shared': AQUA, 'ddtf-gl-pd': YELLOW, 'ddtf-gl-mi': MAGENTA}
RAMP = ['#0d366b', '#184f95', '#256abf', '#3987e5', '#6da7ec', '#9ec5f4', '#b7d3f6', '#cde2fb', '#e6effa', '#f1f6fd']   # rank 1 .. 10
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': GRID, 'axes.labelcolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'figure.facecolor': SURF, 'axes.facecolor': SURF})

# ---- Figure A: rank grid ----
models = [m for m in MODELS if any((t.res.get((ds, 'kfold', m)) or {}).get('pooled') for ds in DATASETS)]   # a model with no complete result yet is left out
fig, ax = plt.subplots(figsize=(10, 5.0), dpi=200)
for i, m in enumerate(models):
    for j, ds in enumerate(DATASETS):
        rk = t.rank.get((ds, 'kfold', m))
        r = t.res.get((ds, 'kfold', m))
        if rk is None:
            ax.add_patch(plt.Rectangle((j, i), 0.96, 0.92, color='#f3f2ef'))
            ax.text(j + 0.48, i + 0.46, 'n.a.' if na(m, ds) else 'running', ha='center', va='center', fontsize=7, color=MUTED)
            continue
        c = RAMP[min(rk[0], len(RAMP)) - 1]
        ax.add_patch(plt.Rectangle((j, i), 0.96, 0.92, color=c))
        ink = '#ffffff' if rk[0] <= 4 else INK
        ax.text(j + 0.48, i + 0.32, f'{rk[0]} / {rk[1]}', ha='center', va='center', fontsize=8.5, color=ink, fontweight='bold')
        ax.text(j + 0.48, i + 0.66, f'{r["pooled"][head(ds)][0]:.3f}', ha='center', va='center', fontsize=7, color=ink)
ax.set_xlim(0, len(DATASETS)); ax.set_ylim(len(models), 0)
ax.set_xticks(np.arange(len(DATASETS)) + 0.48)
ax.set_xticklabels([SHORT[d].replace(' (κ)', '') for d in DATASETS], rotation=0, fontsize=8)
ax.xaxis.tick_top()
ax.set_yticks(np.arange(len(models)) + 0.46)
ax.set_yticklabels([MLABEL[m] for m in models], fontsize=8.5)
for lbl, m in zip(ax.get_yticklabels(), models):
    if m.startswith('ddtf'):
        lbl.set_fontweight('bold'); lbl.set_color(INK)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
fig.text(0.01, 0.01, 'Rank among the models on the same folds (1 = best, darkest) and the K-fold score: balanced accuracy, '
         'Sleep-EDF-78 κ, STEW accuracy.\nL-SeqSleepNet runs on Sleep-EDF-78 only; SEED-V is near chance for every model.',
         fontsize=7.5, color=MUTED)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(os.path.join(OUT, 'fig_ranks.png'), facecolor=SURF)
plt.close(fig)

# ---- Figure B: fixed split -> K-fold ----
sets = [d for d in DATASETS if not d.startswith('STEW')]
fig, axes = plt.subplots(1, len(sets), figsize=(12, 3.9), dpi=200, sharey=False)
for ax, ds in zip(axes, sets):
    h = head(ds)
    pts = []
    for m in MODELS:
        r = t.res.get((ds, 'kfold', m))
        f = fixed.get(m, {}).get(ds)
        if not r or not r.get('pooled') or f is None:
            continue
        pts.append((m, f, r['pooled'][h][0]))
    for m, f, k in sorted(pts, key=lambda p: p[0].startswith('ddtf')):
        col = DCOL.get(m, GREY)
        lw, z = (2.0, 3) if m.startswith('ddtf') else (1.2, 1)
        ax.plot([0, 1], [f, k], color=col, lw=lw, zorder=z, solid_capstyle='round')
        ax.scatter([0, 1], [f, k], s=16, color=col, zorder=z + 1, edgecolors=SURF, linewidths=1)
    lo = min(min(p[1], p[2]) for p in pts); hi = max(max(p[1], p[2]) for p in pts)
    pad = (hi - lo) * 0.08 + 0.005
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlim(-0.25, 1.25)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['fixed', 'K-fold'], fontsize=8)
    ax.set_title(SHORT[ds].replace(' (κ)', '') + (' (κ)' if ds == 'SleepEDF' else ''), fontsize=8.5, color=INK)
    ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.tick_params(axis='y', labelsize=7, length=0); ax.tick_params(axis='x', length=0)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
handles = [plt.Line2D([], [], color=DCOL[m], lw=2, marker='o', ms=4, label=MLABEL[m])
           for m in ('ddtf-gl', 'ddtf-gl-plus', 'ddtf-gl-shared', 'ddtf-gl-pd', 'ddtf-gl-mi')] + \
          [plt.Line2D([], [], color=GREY, lw=1.2, marker='o', ms=4, label='every other model')]
fig.legend(handles=handles, loc='lower center', ncol=6, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(os.path.join(OUT, 'fig_slopes.png'), facecolor=SURF)
plt.close(fig)

# ---- Figure C: the best dDTF-GL setting and every other method, rank against FLOPs (added 2026-12-07) ----
# one panel per dataset; y: rank alone with the other methods (1 at the top), x: inference MFLOPs per sample (log). The best dDTF-GL
# setting (best rank, then fewer FLOPs) in the accent colour, every other method in the muted ink with a direct label; marker shape by
# kind of model (a secondary encoding, so colour is never the only cue). Same numbers as SUMMARY.md / report Table 9.
FAMILY = {'labram': ('s', 'foundation model'), 'cbramod': ('s', 'foundation model'), 'eegnet': ('o', 'small network, raw input'),
          'conformer': ('o', 'small network, raw input'), 'bd-atcnet': ('o', 'small network, raw input'),
          'bd-deepsleepnet': ('^', 'sleep model'), 'lseqsleepnet': ('^', 'sleep model'), 'dgcnn': ('D', 'spectral input (DGCNN)')}
SHORTNAME = {'labram': 'LaBraM', 'cbramod': 'CBraMod', 'eegnet': 'EEGNet', 'conformer': 'Conformer', 'bd-atcnet': 'ATCNet',
             'bd-deepsleepnet': 'DeepSleepNet', 'lseqsleepnet': 'L-SeqSleepNet', 'dgcnn': 'DGCNN'}
def rank_flops(name, figsize, legend_h):
    """Figure C at a given size (the report's square version, the deck's wide one)."""
    fig, axes = plt.subplots(3, 3, figsize=figsize)
    for ax, ds in zip(axes.flat, DATASETS):
        bs = best_setting(t, ds)
        if bs is None:
            ax.set_visible(False)
            continue
        _, rows = bs
        n = rows[0][1]
        for rk, _, m, _, _, sc, f, dd in rows:
            if f is None:
                continue
            if dd:
                ax.scatter([f], [rk], s=70, color=ORANGE, edgecolors=SURF, linewidths=1.5, zorder=4)
                lab = MLABEL[m].replace('dDTF-GL per-dataset set, extended', 'dDTF-GL per-dataset, ext.')
                ax.annotate(lab, (f, rk), xytext=(7, 0), textcoords='offset points', va='center', fontsize=6.8, color=INK, fontweight='bold')
            else:
                ax.scatter([f], [rk], s=30, marker=FAMILY[m][0], color=MUTED, edgecolors=SURF, linewidths=1, zorder=3)
                left = f > 300
                ax.annotate(SHORTNAME[m], (f, rk), xytext=(-6 if left else 6, 0), textcoords='offset points', va='center',
                            ha='right' if left else 'left', fontsize=6.3, color=MUTED)
        ax.set_xscale('log')
        ax.set_xlim(0.1, 20000)
        ax.set_ylim(n + 0.7, 0.3)
        ax.set_yticks(range(1, n + 1))
        ax.set_title(SHORT[ds] + (' (κ)' if ds == 'SleepEDF' else ''), fontsize=8.5, color=INK, loc='left')
        ax.grid(axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.tick_params(labelsize=6.5, length=0)
        for sp in ('top', 'right', 'left'):
            ax.spines[sp].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel('rank (1 = best)', fontsize=7.5)
    for ax in axes[-1, :]:
        ax.set_xlabel('MFLOPs per sample (log)', fontsize=7.5)
    handles = [plt.Line2D([], [], ls='', marker='o', ms=7, color=ORANGE, label='best dDTF-GL setting')] + \
              [plt.Line2D([], [], ls='', marker=mk, ms=5, color=MUTED, label=lab)
               for mk, lab in [('s', 'foundation model'), ('o', 'small network, raw input'), ('^', 'sleep model'), ('D', 'DGCNN (spectral input)')]]
    fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, legend_h, 1, 1), h_pad=1.2)
    fig.savefig(os.path.join(OUT, name), facecolor=SURF, dpi=200)
    plt.close(fig)


rank_flops('fig_rank_flops.png', (7.2, 7.4), 0.035)
rank_flops('fig_rank_flops_wide.png', (11.8, 5.0), 0.06)
print('figures written to', OUT)
