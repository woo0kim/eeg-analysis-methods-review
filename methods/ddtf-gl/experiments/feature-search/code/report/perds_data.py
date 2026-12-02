"""Numbers of the per-dataset feature-search report and deck (make_report_perds.py, make_deck_perds.py), from ../../results:
report.json and baselines.json (test, seeds 0-4), perds_<target>.json (the searches), ranking_perds.json (the rank grid).
Sleep-EDF-78 test rows are kappa over all 21,080 test epochs, as in the 2026-11-29 report; the rank grid uses the 20,976 common
epochs for every model.
"""
import json
import os

import numpy as np
from scipy.stats import ttest_ind

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, '../../results'))
TARGETS = ['BCIC-IV-2a', 'PhysioNet-MI', 'Mumtaz2016', 'MentalArithmetic', 'STEW-rest', 'SleepEDF', 'SEED']
NAME = {'BCIC-IV-2a': 'BCI-IV-2a', 'PhysioNet-MI': 'PhysioNet-MI', 'Mumtaz2016': 'Mumtaz2016', 'MentalArithmetic': 'MentalArithmetic',
        'STEW-rest': 'STEW rest vs. task', 'SleepEDF': 'Sleep-EDF-78 (κ)', 'SEED': 'SEED, subject split'}
SHORT = {'BCIC-IV-2a': 'BCI-IV-2a', 'PhysioNet-MI': 'PhysioNet-MI', 'Mumtaz2016': 'Mumtaz2016', 'MentalArithmetic': 'MentalArithmetic',
         'STEW-rest': 'STEW', 'SleepEDF': 'Sleep-EDF', 'SEED': 'SEED'}
OURS = ('dDTF-GL', 'dDTF-GL+', 'Shared set', 'MI set', 'Per-dataset blocks', 'Per-dataset, tuned chain')
CHAIN0 = dict(dft='1', axb='0', proj='lnt', depth='3', trees='500', lr='0.1')

rep = json.load(open(f'{RES}/report.json'))
base = json.load(open(f'{RES}/baselines.json'))
RK = json.load(open(f'{RES}/ranking_perds.json'))
PD = {t: json.load(open(f'{RES}/perds_{t}.json')) for t in TARGETS}
FIN = json.load(open(f'{RES}/finals.json'))
MR = {d['model']: d['mean_rank'] for d in RK['mean_rank']}


def welch(a, b):
    return float(ttest_ind(a, b, equal_var=False).pvalue)


def pv(p):
    return '< 0.001' if p < 0.001 else f'= {p:.3f}' if p < 0.01 else f'= {p:.2f}'


def sgn(d):
    return f"{'+' if d >= 0 else '−'}{abs(d):.3f}"


def chain_parts(ch):
    return dict(kv.split('=') for kv in ch.split(';'))


def chain_desc(ch):
    """What the selected chain changes against the fixed one, in words."""
    c, out = chain_parts(ch), []
    proj = {'lnt': None, 'lnt+lda': 'LNT + LDA', 'lnt+lda+svml': 'LNT + LDA + linear SVM', 'lnt+lda+svml+svmr': 'LNT + LDA + both SVMs',
            'lda+svml+svmr': 'LDA + both SVMs, no LNT'}[c['proj']]
    if proj:
        out.append(proj)
    if c['dft'] != '1':
        out.append(f"DFT keeps {float(c['dft']):g}")
    if c['axb'] == '1':
        out.append('AXB on')
    if (c['depth'], c['trees'], c['lr']) != ('3', '500', '0.1'):
        out.append(f"depth {c['depth']}, {int(c['trees']):,} trees, lr {c['lr']}")
    return '; '.join(out) or 'unchanged'


def path(t):
    """[(label, validation score)] of the greedy steps that were kept, and the best rejected candidate at the stop."""
    steps, prev = [], []
    stop = None
    for s in PD[t]['trace']:
        if s['rep'] is None:
            done = {r: v for r, v in s['candidates'].items() if v is not None}
            top = max(done, key=done.get)
            stop = ('+ ' + '+'.join(b for b in top.split('+') if b not in prev), done[top])
            continue
        blocks = s['rep'].split('+')
        added = [b for b in blocks if b not in prev]
        steps.append((s['rep'] if not prev else '+ ' + '+'.join(added), s['score']))
        prev = blocks
    return steps, stop


def per_seed(label, t):
    return rep[label]['targets'][t]['per_seed']


def rank_row(t, model):
    rows = RK['datasets'][t]['rows']
    for i, r in enumerate(rows, 1):
        if r['model'] == model:
            return i, len(rows), r
    return None, len(rows), None


ROW = {}
for t in TARGETS:
    gp, gl, sh = base[t]['ddtf-gl-plus']['per_seed'], base[t]['ddtf-gl']['per_seed'], per_seed('univ_greedy3', t)
    pf, pc = per_seed(f'pd_feat_{t}', t), per_seed(f'pd_full_{t}', t)
    other = next(r for r in RK['datasets'][t]['rows'] if r['model'] not in OURS)
    steps, stop = path(t)
    ROW[t] = dict(
        gl=np.mean(gl), gp=np.mean(gp), gp_sd=np.std(gp, ddof=1), sh=np.mean(sh), sh_sd=np.std(sh, ddof=1),
        pf=np.mean(pf), pf_sd=np.std(pf, ddof=1), pc=np.mean(pc), pc_sd=np.std(pc, ddof=1),
        p_pf_sh=welch(pf, sh), p_pc_gp=welch(pc, gp), p_pc_pf=welch(pc, pf) if pc != pf else 1.0, p_pc_sh=welch(pc, sh),
        feat=PD[t]['selected'], val_feat=PD[t]['selected_score'], chain=PD[t]['chain'], val_chain=PD[t]['chain_score'],
        chain_desc=chain_desc(PD[t]['chain']), chain_same=PD[t]['chain'] == FIN[f'pd_feat_{t}']['chain'],
        steps=steps, stop=stop, metric=PD[t]['metric'],
        other=(other['model'].replace(' (bd)', ''), other['mean']),
        rank=rank_row(t, 'Per-dataset, tuned chain'), rank_sh=rank_row(t, 'Shared set'))

# run counts: every run directory in ../../logs, less the 1,096 of the 2026-11-29 search (826 validation, 270 test)
import glob  # noqa: E402
LOGS = os.path.normpath(os.path.join(HERE, '../../logs'))
N_NEW_SEARCH = len(glob.glob(f'{LOGS}/*/search/*/metrics.json')) - 826
N_NEW_FINAL = len(glob.glob(f'{LOGS}/*/final/*/metrics.json')) - 270
