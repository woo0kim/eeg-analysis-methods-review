"""Figures A-C of the 2026-11-29 dDTF-GL weekly report and deck (docs/reports/ddtf-gl), from ../results.
  python fs_figs.py     -> ../results/figures/
  fig_screen_{slide,doc}.png  Figure A: validation share of the best single block, every block x target (screen.json)
  fig_test_{slide,doc}.png    Figure B: test scores, dDTF-GL -> dDTF-GL+ -> shared set / MI set, best other model (report.json,
                              baselines.json; best other model from ranking.json)
  fig_ranks_{slide,doc}.png   Figure C: the rank grid with the two new settings (ranking.json, fs_rank.py)
and, once the per-dataset search (fs_perds.py) has its final runs, the figures of the report that follows it:
  fig_perds_{slide,doc}.png        test scores: dDTF-GL+, shared set, per-dataset blocks, per-dataset blocks + tuned chain
  fig_ranks_perds_{slide,doc}.png  the rank grid with the per-dataset settings added (ranking_perds.json, fs_rank.py --perds)
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_hex, to_rgb  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.environ.get('FS_RESULTS', os.path.join(os.path.dirname(HERE), 'results'))
OUT = os.path.join(D, 'figures')
os.makedirs(OUT, exist_ok=True)
BG, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e5e5e1'
GREY, GREEN, BLUE, ORANGE = '#9a9993', '#1f9e74', '#2b6cb0', '#d9822b'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.facecolor': BG, 'figure.facecolor': BG,
                     'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK})

TARGETS = ['BCIC-IV-2a', 'PhysioNet-MI', 'Mumtaz2016', 'MentalArithmetic', 'STEW-rest', 'SleepEDF', 'SEED']
NAME = {'BCIC-IV-2a': 'BCI-IV-2a', 'PhysioNet-MI': 'PhysioNet-MI', 'Mumtaz2016': 'Mumtaz2016',
        'MentalArithmetic': 'MentalArithmetic', 'STEW-rest': 'STEW rest vs. task', 'SleepEDF': 'Sleep-EDF-78 (κ)', 'SEED': 'SEED, subject split'}

# ---------- Figure A: screen ----------
screen = json.load(open(f'{D}/screen.json'))
val, metric = screen['val'], screen['metric']
chance = {t: (0.5 if metric[t] == 'roc_auc' else 0.0) for t in TARGETS}
blocks = list(val)
best = {t: max(val[b][t] for b in blocks if val[b].get(t) is not None) for t in TARGETS}
share = {b: {t: (None if val[b].get(t) is None else (val[b][t] - chance[t]) / (best[t] - chance[t])) for t in TARGETS} for b in blocks}
order = sorted(blocks, key=lambda b: -np.mean([share[b][t] for t in TARGETS if share[b][t] is not None]))
SHORT = {'BCIC-IV-2a': 'BCI-IV-2a', 'PhysioNet-MI': 'PhysioNet\n-MI', 'Mumtaz2016': 'Mumtaz\n2016', 'MentalArithmetic': 'Mental\nArithmetic',
         'STEW-rest': 'STEW', 'SleepEDF': 'Sleep-EDF', 'SEED': 'SEED'}
FAM = {'ddtf': 'existing', 'graph': 'existing', 'spec': 'existing', 'spect': 'existing', 'wav': 'wavelet', 'wavt': 'wavelet', 'wava': 'wavelet',
       'ratio': 'ratio', 'rtime': 'ratio', 'asym': 'ratio', 'stat': 'statistical', 'statt': 'statistical', 'coh': 'coherence', 'icoh': 'coherence'}


def fig_screen(w, h, fs, path):
    fig, ax = plt.subplots(figsize=(w, h), dpi=200)
    M = np.array([[np.nan if share[b][t] is None else share[b][t] for t in TARGETS] for b in order])
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list('g', ['#f4f4f1', '#9fd3c1', GREEN, '#0f5c44'])
    cmap.set_bad('#ffffff')
    ax.imshow(np.clip(M, 0, 1), cmap=cmap, vmin=0, vmax=1, aspect='auto')
    for i, b in enumerate(order):
        for j, t in enumerate(TARGETS):
            v = M[i, j]
            s = '–' if np.isnan(v) else f'{v:.2f}'
            ax.text(j, i, s, ha='center', va='center', fontsize=fs - 1, color=('white' if (not np.isnan(v) and v > 0.62) else INK))
    ax.set_xticks(range(len(TARGETS)), [SHORT[t] for t in TARGETS], fontsize=fs - 1)
    ax.set_yticks(range(len(order)), [f'{b}  ({FAM[b]})' for b in order], fontsize=fs - 1)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xticks(np.arange(-.5, len(TARGETS)), minor=True); ax.set_yticks(np.arange(-.5, len(order)), minor=True)
    ax.grid(which='minor', color=BG, linewidth=2); ax.tick_params(which='minor', length=0)
    for lab in ax.get_yticklabels():
        if lab.get_text().split()[0] in ('wav', 'wava', 'asym', 'statt'): lab.set_fontweight('bold')
    fig.tight_layout()
    fig.savefig(path, facecolor=BG, bbox_inches='tight', pad_inches=0.12); plt.close(fig)


# ---------- Figure B: test ----------
rep = json.load(open(f'{D}/report.json'))
base = json.load(open(f'{D}/baselines.json'))
RANK = json.load(open(f'{D}/ranking.json'))['datasets']
OURS = ('dDTF-GL', 'dDTF-GL+', 'Shared set', 'MI set')
BEST = {t: next((r['model'].replace(' (bd)', ''), round(r['mean'], 4)) for r in RANK[t]['rows'] if r['model'] not in OURS) for t in TARGETS}


def mi_set(t):
    lab = 'mi_greedy' if t in rep['mi_greedy']['targets'] else 'mi_greedy_rest'
    return rep[lab]['targets'][t]['mean']


def fig_test(w, h, fs, path, ann=True):
    fig, ax = plt.subplots(figsize=(w, h), dpi=200)
    ys = np.arange(len(TARGETS))[::-1]
    for y, t in zip(ys, TARGETS):
        gl, glp = base[t]['ddtf-gl']['mean'], base[t]['ddtf-gl-plus']['mean']
        sh, mi = rep['univ_greedy3']['targets'][t]['mean'], mi_set(t)
        lo, hi = min(gl, glp, sh), max(gl, glp, sh)
        ax.plot([lo, hi], [y, y], color=GREY, lw=2.2, zorder=1, solid_capstyle='round')
        ax.scatter([mi], [y], s=55, facecolor=BG, edgecolor=ORANGE, lw=1.8, zorder=3)
        ax.scatter([gl], [y], s=70, color=GREY, zorder=2)
        ax.scatter([glp], [y], s=70, color=GREEN, zorder=3)
        ax.scatter([sh], [y], s=90, color=BLUE, zorder=4)
        bn, bv = BEST[t]
        ax.plot([bv, bv], [y - 0.22, y + 0.22], color=INK, lw=2.6, zorder=5)
        if ann:
            xr = max(hi, bv, mi) + 0.022
            ax.text(xr, y, f'{glp:.3f} → {sh:.3f}   best other: {bn} {bv:.3f}', va='center', fontsize=fs - 2, color=INK2)
    ax.set_yticks(ys, [NAME[t] for t in TARGETS], fontsize=fs)
    ax.set_xlim(0.2, 1.31 if ann else 1.0)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0]); ax.tick_params(axis='x', labelsize=fs - 1)
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', color=GRID); ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
    ax.set_xlabel('balanced accuracy · accuracy (STEW) · κ (Sleep-EDF); subject-independent test sets, mean of seeds 0–4', fontsize=fs - 2)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker='o', ls='', color=GREY, ms=7, label='dDTF-GL'),
          Line2D([], [], marker='o', ls='', color=GREEN, ms=7, label='dDTF-GL+ (tuned per dataset)'),
          Line2D([], [], marker='o', ls='', color=BLUE, ms=8, label='wav+wava+asym+statt (one shared set)'),
          Line2D([], [], marker='o', ls='', mfc=BG, mec=ORANGE, mew=1.8, ms=7, label='wava+rtime+asym (motor imagery set)'),
          Line2D([], [], marker='|', ls='', color=INK, ms=10, mew=2.6, label='best other model')]
    ax.legend(handles=hs, loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False, fontsize=fs - 2, handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout()
    fig.savefig(path, facecolor=BG, bbox_inches='tight', pad_inches=0.12); plt.close(fig)


# ---------- Figure C: rank grid ----------
SEP = '#5f5e5c'
INK2C = '#4d4d4d'
NA_FILL, NA_INK = '#f1f0ec', '#9a9993'
RAMP = ['#174a8c', '#1e5ba8', '#256dc4', '#3a82d9', '#6aa0e3', '#9abfec', '#bbd3f2', '#d5e4f7', '#eef4fb']  # sampled from the 11/20 grid

COLS = [('BCIC-IV-2a', 'BCI-\nIV-2a'), ('PhysioNet-MI', 'Physio-\nNet-MI'), ('Mumtaz2016', 'Mumtaz-\n2016'), ('MentalArithmetic', 'Mental\nArith.'),
        ('STEW-rest', 'STEW\n2-class'), ('STEW-rating3', 'STEW\n3-level'), ('SEED', 'SEED\nsubject'), ('SEED-V', 'SEED-V\nsubject\n(chance)'),
        ('SleepEDF', 'Sleep-\nEDF-78\n(κ)')]
TOP = [(0, 1, 'motor\nimagery'), (2, 5, 'resting and task states\n(depression, stress, workload)'), (6, 7, 'emotion,\nunseen subjects'), (8, 8, 'sleep')]
GROUPS = [('Foundation\nmodels', [('LaBraM-Base', 'LaBraM-Base'), ('CBraMod', 'CBraMod')]),
          ('Small,\nraw input', [('EEGNet', 'EEGNet'), ('EEG Conformer', 'EEG Conformer'), ('ATCNet (bd)', 'ATCNet (bd)')]),
          ('Sleep\nmodels', [('DeepSleepNet (bd)', 'DeepSleepNet (bd)'), ('L-SeqSleepNet', 'L-SeqSleepNet')]),
          ('Spectral\ninput', [('DGCNN', 'DGCNN'), ('dDTF-GL', 'dDTF-GL')]),
          ('Tuned\nhere', [('dDTF-GL+', 'dDTF-GL+'), ('Shared set', 'dDTF-GL, shared set'), ('MI set', 'dDTF-GL, MI set')])]
LABEL_COLOR = {'dDTF-GL+': '#1f9e74', 'Shared set': '#2b6cb0', 'MI set': '#d9822b'}
NEW = ('Shared set', 'MI set')
CHANCE_COL = 'SEED-V'


def ramp(f):
    x = f * (len(RAMP) - 1); i = min(int(x), len(RAMP) - 2); t = x - i
    a, b = np.array(to_rgb(RAMP[i])), np.array(to_rgb(RAMP[i + 1]))
    return a * (1 - t) + b * t


def rank_of(col, model, rank=None):
    rows = (rank or RANK)[col]['rows']
    for i, r in enumerate(rows, 1):
        if r['model'] == model: return i, len(rows)
    return None, len(rows)


def fig_ranks(path, scale=1.0, groups=None, rank=None, new=NEW, label_color=None):
    GROUPS_ = groups or GROUPS
    LABEL_COLOR_ = label_color or LABEL_COLOR
    cw, ch, gap = 0.86, 0.56, 0.06
    nrow = sum(len(g[1]) for g in GROUPS_)
    x0 = 3.75
    W = x0 + len(COLS) * cw + 0.05
    H = 1.05 + nrow * ch + 0.95
    fig = plt.figure(figsize=(W * scale, H * scale), dpi=110)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis('off')
    fig.patch.set_facecolor(BG)
    fs = 14.5
    y = 1.05
    for a, b, lab in TOP:
        xa, xb = x0 + a * cw + 0.06, x0 + (b + 1) * cw - 0.06
        ax.text((xa + xb) / 2, 0.86, lab, ha='center', va='bottom', fontsize=fs - 3, color=INK, linespacing=1.0)
        ax.plot([xa, xb], [0.92, 0.92], color=SEP, lw=1.6)
    for gi, (glab, rows) in enumerate(GROUPS_):
        if gi: ax.plot([0.1, W - 0.02], [y - gap / 2 + 0.0, y - gap / 2], color=SEP, lw=1.2)
        gy = y + len(rows) * ch / 2
        ax.text(0.12, gy, glab, ha='left', va='center', fontsize=fs - 2, color=INK2C, fontweight='bold', linespacing=1.0)
        for key, lab in rows:
            ax.text(x0 - 0.1, y + ch / 2, lab, ha='right', va='center', fontsize=fs, color=LABEL_COLOR_.get(key, INK),
                    fontweight='bold' if key in LABEL_COLOR_ else 'normal')
            for j, (col, _) in enumerate(COLS):
                cx = x0 + j * cw
                r, n = rank_of(col, key, rank)
                if r is None:
                    txt = 'n.r.' if key in new else 'n.a.'
                    fill, ink, bold = NA_FILL, NA_INK, False
                else:
                    f = (r - 1) / (n - 1)
                    fill = ramp(f); ink = 'white' if f < 0.4 else INK; bold = r == 1; txt = f'{r}/{n}'
                if col == CHANCE_COL:
                    fill = np.array(to_rgb(fill)) * 0.45 + np.array(to_rgb('#f0f0f0')) * 0.55
                    ink = INK2C if r is not None else NA_INK
                    bold = False
                ax.add_patch(plt.Rectangle((cx + 0.03, y + 0.03), cw - 0.06, ch - 0.06, color=to_hex(fill), lw=0))
                ax.text(cx + cw / 2, y + ch / 2 + 0.01, txt, ha='center', va='center', fontsize=fs - (3 if r is None else 0),
                        color=ink, fontweight='bold' if bold else 'normal')
            y += ch
        y += gap
    for j, (_, lab) in enumerate(COLS):
        ax.text(x0 + j * cw + cw / 2, y + 0.05, lab, ha='center', va='top', fontsize=fs - 3, color=INK2C, linespacing=1.0)
    fig.savefig(path, facecolor=BG); plt.close(fig)


fig_screen(8.2, 4.6, 11, f'{OUT}/fig_screen_slide.png')
fig_screen(6.4, 4.6, 10, f'{OUT}/fig_screen_doc.png')
fig_test(8.6, 4.6, 13, f'{OUT}/fig_test_slide.png')
fig_test(8.0, 4.8, 13, f'{OUT}/fig_test_doc.png')
fig_ranks(f'{OUT}/fig_ranks_doc.png')
fig_ranks(f'{OUT}/fig_ranks_slide.png')

# ---------- the per-dataset search (fs_perds.py) ----------
PURPLE, PLUM = '#8a63c4', '#4b2a7b'
if os.path.exists(f'{D}/ranking_perds.json'):
    RANK_PD = json.load(open(f'{D}/ranking_perds.json'))['datasets']
    NEW_PD = NEW + ('Per-dataset blocks', 'Per-dataset, tuned chain')
    GROUPS_PD = GROUPS[:-1] + [('Tuned\nhere', GROUPS[-1][1] + [('Per-dataset blocks', 'dDTF-GL, per-dataset blocks'),
                                                              ('Per-dataset, tuned chain', '+ tuned chain')])]
    COLOR_PD = dict(LABEL_COLOR, **{'Per-dataset blocks': PURPLE, 'Per-dataset, tuned chain': PLUM})

    def pd(kind, t):
        return rep[f'{kind}_{t}']['targets'][t]['mean']

    def fig_perds(w, h, fs, path):
        fig, ax = plt.subplots(figsize=(w, h), dpi=200)
        ys = np.arange(len(TARGETS))[::-1]
        for y, t in zip(ys, TARGETS):
            glp, sh = base[t]['ddtf-gl-plus']['mean'], rep['univ_greedy3']['targets'][t]['mean']
            pf, pc = pd('pd_feat', t), pd('pd_full', t)
            lo, hi = min(glp, sh, pf, pc), max(glp, sh, pf, pc)
            ax.plot([lo, hi], [y, y], color=GREY, lw=2.2, zorder=1, solid_capstyle='round')
            ax.scatter([glp], [y], s=70, color=GREEN, zorder=2)
            ax.scatter([sh], [y], s=80, color=BLUE, zorder=3)
            ax.scatter([pf], [y], s=75, facecolor=BG, edgecolor=PURPLE, lw=2.0, zorder=4)
            ax.scatter([pc], [y], s=90, color=PLUM, zorder=5)
            bn, bv = BEST[t]
            ax.plot([bv, bv], [y - 0.22, y + 0.22], color=INK, lw=2.6, zorder=6)
            xr = max(hi, bv) + 0.022
            ax.text(xr, y, f'{glp:.3f} → {pc:.3f}   best other: {bn} {bv:.3f}', va='center', fontsize=fs - 2, color=INK2)
        ax.set_yticks(ys, [NAME[t] for t in TARGETS], fontsize=fs)
        ax.set_xlim(0.2, 1.31)
        ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0]); ax.tick_params(axis='x', labelsize=fs - 1)
        ax.tick_params(axis='y', length=0)
        ax.grid(axis='x', color=GRID); ax.set_axisbelow(True)
        for s_ in ('top', 'right', 'left'): ax.spines[s_].set_visible(False)
        ax.spines['bottom'].set_color(GRID)
        ax.set_xlabel('balanced accuracy · accuracy (STEW) · κ (Sleep-EDF); subject-independent test sets, mean of seeds 0–4', fontsize=fs - 2,
                      loc='left')
        from matplotlib.lines import Line2D
        hs = [Line2D([], [], marker='o', ls='', color=GREEN, ms=7, label='dDTF-GL+ (preset blocks, tuned chain)'),
              Line2D([], [], marker='o', ls='', color=BLUE, ms=7, label='shared set (one set, fixed chain)'),
              Line2D([], [], marker='o', ls='', mfc=BG, mec=PURPLE, mew=2.0, ms=7, label='per-dataset blocks, fixed chain'),
              Line2D([], [], marker='o', ls='', color=PLUM, ms=8, label='per-dataset blocks + tuned chain'),
              Line2D([], [], marker='|', ls='', color=INK, ms=10, mew=2.6, label='best other model')]
        ax.legend(handles=hs, loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False, fontsize=fs - 2, handletextpad=0.3,
                  columnspacing=1.2)
        fig.tight_layout()
        fig.savefig(path, facecolor=BG, bbox_inches='tight', pad_inches=0.12); plt.close(fig)

    fig_perds(8.6, 4.6, 13, f'{OUT}/fig_perds_slide.png')
    fig_perds(8.0, 4.8, 13, f'{OUT}/fig_perds_doc.png')
    for v in ('doc', 'slide'):
        fig_ranks(f'{OUT}/fig_ranks_perds_{v}.png', groups=GROUPS_PD, rank=RANK_PD, new=NEW_PD, label_color=COLOR_PD)
print(sorted(os.listdir(OUT)))
