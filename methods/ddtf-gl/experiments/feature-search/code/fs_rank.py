"""The rank grid of SUMMARY.md Section 3 (fixed splits; the 11/17 and 11/20 reports' Figure C) with the two new dDTF-GL settings: every
ranked model on each of the seven feature-search datasets, best first: mean ± SD over seeds, Welch p against the best. The
repository's models are read with the repository's own loaders (tools/compare_*.py and the pipeline experiments' results.json, the
same numbers as the 11/20 report's Table 1); the new settings from ../results (report.json, sleepedf_common.json). STEW 3 levels and
SEED-V, which the feature search did not run, rank the repository's models only.
  python fs_rank.py           -> ../results/ranking.json, ../results/ranking.txt
  python fs_rank.py --perds   the same with the per-dataset search's two settings added (fs_perds.py: pd_feat_<target>, pd_full_<target>)
                              -> ../results/ranking_perds.json, ../results/ranking_perds.txt
"""
import contextlib
import io
import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get('FS_RESULTS', os.path.join(os.path.dirname(HERE), 'results'))
REPO = os.path.abspath(os.path.join(HERE, '../../../../..'))
sys.path.insert(0, os.path.join(REPO, 'tools'))
import compare_seed, compare_stew, compare_sleepedf  # noqa: E402,E401

rep = json.load(open(f'{RES}/report.json'))
sleep_common = json.load(open(f'{RES}/sleepedf_common.json'))
NEW = {'Shared set': ('univ_greedy3', 'wav+wava+statt'), 'MI set': (None, 'wava+rtime')}  # Sleep-EDF feats (asym is not defined there)
PERDS = '--perds' in sys.argv[1:]
if PERDS:      # label prefix; Sleep-EDF's common-epoch κ is stored under the label (fs_collect.py)
    NEW.update({'Per-dataset blocks': ('pd_feat', None), 'Per-dataset, tuned chain': ('pd_full', None)})
OUTNAME = 'ranking_perds' if PERDS else 'ranking'
WID = 24 if PERDS else 18

# ---- repository models (same selection as compare_methods.py's last table and SUMMARY.md's rank grid)
RANKED = ['EEGNet', 'EEG Conformer', 'ATCNet (bd)', 'DeepSleepNet (bd)', 'DGCNN', 'dDTF-GL', 'dDTF-GL+', 'LaBraM-Base', 'CBraMod']
CBR = {'EEGNet': ('methods/eegnet/experiments/pytorch-cbramod-splits', 'eegnet'),
       'CBraMod': ('methods/cbramod/experiments/finetune-public-datasets', 'pretrained'),
       'LaBraM-Base': ('methods/labram/experiments/finetune-cbramod-splits', 'labram'),
       'DGCNN': ('methods/dgcnn/experiments/cbramod-splits', 'dgcnn'),
       'dDTF-GL': ('methods/ddtf-gl/experiments/cbramod-splits', 'ddtf-gl'),
       'EEG Conformer': ('methods/eeg-conformer/experiments/cbramod-splits', 'conformer'),
       'ATCNet (bd)': ('methods/atcnet/experiments/braindecode-cbramod-splits', 'bd-atcnet'),
       'DeepSleepNet (bd)': ('methods/deepsleepnet/experiments/braindecode-cbramod-splits', 'bd-deepsleepnet'),
       'dDTF-GL+': ('methods/ddtf-gl/experiments/cbramod-splits', 'ddtf-gl-plus')}
runs = {e: json.load(open(os.path.join(REPO, e, 'results/results.json')))['runs'] for e, _ in CBR.values()}


def cbr_vals(model, ds):
    exp, setting = CBR[model]
    return [r['metrics'][r['metric_names'].index('balanced_acc')] for r in runs[exp]
            if r['dataset'] == ds and r['setting'] == setting and r['seed'] in range(5)]


stew = compare_stew.load()
seed = compare_seed.load()
sleep, n_epochs = compare_sleepedf.load()
assert n_epochs == 20976

TARGETS = [  # fs target, name, metric label, repo values
    ('BCIC-IV-2a', 'BCI-IV-2a', 'balanced accuracy', lambda m: cbr_vals(m, 'BCIC-IV-2a')),
    ('PhysioNet-MI', 'PhysioNet-MI', 'balanced accuracy', lambda m: cbr_vals(m, 'PhysioNet-MI')),
    ('Mumtaz2016', 'Mumtaz2016', 'balanced accuracy', lambda m: cbr_vals(m, 'Mumtaz2016')),
    ('MentalArithmetic', 'MentalArithmetic', 'balanced accuracy', lambda m: cbr_vals(m, 'MentalArithmetic')),
    ('STEW-rest', 'STEW rest vs. task', 'accuracy', lambda m: compare_stew.vals(stew, 'rest-task', m, 'accuracy')),
    ('SleepEDF', 'Sleep-EDF-78', 'κ', lambda m: compare_sleepedf.vals(sleep, m, 'kappa') if m in sleep else []),
    ('SEED', 'SEED, subject split', 'balanced accuracy', lambda m: compare_seed.vals(seed, 'SEED', 'subject', m, 'balanced_acc')),
]
OLD_ONLY = [  # settings of the rank grid that the feature search did not run: the repository's models only
    ('STEW-rating3', 'STEW 3 levels', 'accuracy', lambda m: compare_stew.vals(stew, 'rating3', m, 'accuracy')),
    ('SEED-V', 'SEED-V, subject split', 'balanced accuracy', lambda m: compare_seed.vals(seed, 'SEED-V', 'subject', m, 'balanced_acc')),
]
EXTRA = {'SleepEDF': ['L-SeqSleepNet']}   # the rank grid's tenth Sleep-EDF model (own released training, 3 runs)


def new_vals(name, t):
    if NEW[name][0] in ('pd_feat', 'pd_full'):
        label = f'{NEW[name][0]}_{t}'
        if t == 'SleepEDF':
            return [sleep_common[label][str(s)]['common'] for s in range(5)]
        return rep[label]['targets'][t]['per_seed']
    if t == 'SleepEDF':
        return [sleep_common[NEW[name][1]][str(s)]['common'] for s in range(5)]
    label = NEW[name][0] or ('mi_greedy' if t in ('BCIC-IV-2a', 'PhysioNet-MI') else 'mi_greedy_rest')
    return rep[label]['targets'][t]['per_seed']


out = {}
_txt = io.StringIO()
_ctx = contextlib.redirect_stdout(_txt)
_ctx.__enter__()
for t, name, metric, get in TARGETS + OLD_ONLY:
    vals = {m: get(m) for m in RANKED + EXTRA.get(t, [])}
    vals = {m: v for m, v in vals.items() if len(v) >= 3}
    if t not in dict((x[0], 1) for x in OLD_ONLY):
        for nm in NEW: vals[nm] = new_vals(nm, t)
    order = sorted(vals, key=lambda m: -np.mean(vals[m]))
    best = order[0]
    rows = []
    for m in order:
        v = vals[m]
        p = None if m == best else float(stats.ttest_ind(vals[best], v, equal_var=False).pvalue)
        rows.append(dict(model=m, mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)), n=len(v), p=p))
    out[t] = dict(name=name, metric=metric, rows=rows)
    print(f'### {name} ({metric}, n = {len(order)})')
    for i, r in enumerate(rows, 1):
        ps = '' if r['p'] is None else (' (p < 0.001)' if r['p'] < 0.001 else f" (p = {r['p']:.3f})")
        print(f"{i:2d}. {r['model']:{WID}s} {r['mean']:.4f} ± {r['sd']:.4f}{ps}{'' if r['n'] == 5 else '  [' + str(r['n']) + ' runs]'}")
    print()

# ---- mean rank over the seven datasets (models ranked on all seven; L-SeqSleepNet runs only on Sleep-EDF)
ranks = {}
for t, d in out.items():
    if t in dict((x[0], 1) for x in OLD_ONLY): continue
    for i, r in enumerate(d['rows'], 1): ranks.setdefault(r['model'], []).append(i)
mean_rank = sorted(((float(np.mean(v)), m, v) for m, v in ranks.items() if len(v) == len(TARGETS)))
print('mean rank over the 7 datasets every row has (STEW 3 levels and SEED-V: the repository models only):')
for mr, m, v in mean_rank: print(f'  {m:{WID}s} {mr:.2f}  {v}')
_ctx.__exit__(None, None, None)
json.dump(dict(datasets=out, mean_rank=[dict(model=m, mean_rank=mr, ranks=v) for mr, m, v in mean_rank]), open(f'{RES}/{OUTNAME}.json', 'w'), indent=1)
open(f'{RES}/{OUTNAME}.txt', 'w').write(_txt.getvalue())
print(_txt.getvalue(), end='')
