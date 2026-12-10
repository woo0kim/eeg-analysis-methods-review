"""Figure of the 2026-12-10 report and deck, from tools/folds/results/improve_rounds.json (tools/folds/improve_rounds.py):

  fig_sleep.png / fig_sleep_wide.png   Sleep-EDF-78 under subject K-fold. Left: kappa of every method, the networks in grey, the
                                       previous best dDTF-GL setting in blue, the new one (second stage inside the 20-epoch sequence) in
                                       orange and, hatched, the same with L-SeqSleepNet's 200-epoch context. Right: recall per sleep
                                       stage on the test subjects, previous vs new.

usage: python make_figs_1210.py <repo> <out dir>
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO, OUT = sys.argv[1:3]
D = json.load(open(os.path.join(REPO, 'tools/folds/results/improve_rounds.json')))['SleepEDF']
INK, MUTED, GRID, SURF, GREY = '#0b0b0b', '#52514e', '#e4e3df', '#ffffff', '#b9b8b2'
BLUE, ORANGE = '#2a78d6', '#eb6834'          # categorical slots 1-2 of the dataviz palette (validated for make_figs.py)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': GRID, 'axes.labelcolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'figure.facecolor': SURF, 'axes.facecolor': SURF})
cand = {c['name']: c for c in D['rounds']['2']['candidates'] if not c['trainval']}
lcand = {c['name']: c for c in D['rounds']['L']['candidates'] if not c['trainval']}
bars = [(n['label'], n['score'], GREY, None) for n in D['networks']]
bars += [('dDTF-GL, previous best', D['previous']['score'], BLUE, None),
         ('dDTF-GL, new (±10 epochs)', cand['slb+slp+stk10']['score'], ORANGE, None),
         ('dDTF-GL, new, L-SeqSleepNet\'s context (±100)', lcand['L100']['score'], ORANGE, '////')]
bars.sort(key=lambda b: b[1])


def draw(name, figsize):
    fig, (a, b) = plt.subplots(1, 2, figsize=figsize, gridspec_kw=dict(width_ratios=[1.25, 1]))
    y = np.arange(len(bars))
    for i, (lab, v, colr, hatch) in enumerate(bars):
        a.barh(i, v - 0.6, left=0.6, height=0.62, color=SURF if hatch else colr, edgecolor=colr if hatch else SURF,
               hatch=hatch, linewidth=1.2 if hatch else 2)
        a.text(v + 0.003, i, f'{v:.3f}', va='center', fontsize=8, color=INK)
    a.set_yticks(y, [b_[0] for b_ in bars], fontsize=8)
    for t_, b_ in zip(a.get_yticklabels(), bars):
        t_.set_color(INK if b_[2] != GREY else MUTED)
    a.set_xlim(0.6, 0.80)
    a.set_xlabel('κ (subject K-fold, 10 folds)')
    a.grid(axis='x', color=GRID, linewidth=0.6)
    a.set_axisbelow(True)
    a.set_title('Every method on Sleep-EDF-78', fontsize=10, color=INK, loc='left')
    for s in ('top', 'right', 'left'):
        a.spines[s].set_visible(False)
    stages = list(cand['base']['recall'])
    x = np.arange(len(stages))
    w = 0.38
    for off, c, colr, lab in ((-w / 2, cand['base'], BLUE, 'previous best'), (w / 2, cand['slb+slp+stk10'], ORANGE, 'new (±10 epochs)')):
        v = [c['recall'][s] for s in stages]
        b.bar(x + off, v, w - 0.04, color=colr, label=lab, edgecolor=SURF, linewidth=1.5)
    for i, s in enumerate(stages):
        d = cand['slb+slp+stk10']['recall'][s] - cand['base']['recall'][s]
        top = max(cand['slb+slp+stk10']['recall'][s], cand['base']['recall'][s])
        b.text(i, top + 0.02, '0.00' if abs(d) < 0.005 else f'{d:+.2f}', ha='center', fontsize=7.5, color=INK)
    b.set_xticks(x, stages)
    b.set_ylim(0, 1.08)
    b.set_ylabel('recall on the test subjects')
    b.grid(axis='y', color=GRID, linewidth=0.6)
    b.set_axisbelow(True)
    b.legend(frameon=False, fontsize=8, loc='upper center', ncol=1, bbox_to_anchor=(0.5, -0.09))
    b.set_title('Recall per sleep stage', fontsize=10, color=INK, loc='left')
    for s in ('top', 'right'):
        b.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), facecolor=SURF, dpi=200, bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)


draw('fig_sleep.png', (7.4, 3.6))
draw('fig_sleep_wide.png', (11.8, 4.6))
print('figures written to', OUT)
