"""Tables of the LOSO / K-fold results (collect.py output): every model per dataset and protocol, ranked, with paired tests against the
best, and dDTF-GL's standing under each protocol.

Headline metric per dataset, as in the fixed-split tables: balanced accuracy (CBraMod's four datasets, SEED, SEED-V), kappa (Sleep-EDF),
accuracy (STEW). The score is pooled over folds (every sample predicted once by a model that never saw its subject), mean ± SD over
seeds. Tests (Wilcoxon signed-rank, two-sided, each model against the protocol's best): LOSO pairs the subjects (each subject's
accuracy); K-fold pairs the (seed, fold) runs on the headline metric. No multiple-comparison correction.

usage: python compare.py <collect out dir> [<collect out dir> ...] > tables.md      (each dir holds results.json and runs.json)
"""
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

ORDER = ['BCIC-IV-2a', 'PhysioNet-MI', 'Mumtaz2016', 'MentalArithmetic', 'SleepEDF', 'SEED', 'SEED-V', 'STEW-rest', 'STEW-rating3']
LABEL = {'BCIC-IV-2a': 'BCI-IV-2a', 'SleepEDF': 'Sleep-EDF-78', 'STEW-rest': 'STEW, rest vs. task', 'STEW-rating3': 'STEW, 3 levels'}
MODEL = {'eegnet': 'EEGNet', 'conformer': 'EEG Conformer', 'bd-atcnet': 'ATCNet (bd)', 'bd-deepsleepnet': 'DeepSleepNet (bd)',
         'dgcnn': 'DGCNN', 'labram': 'LaBraM-Base', 'cbramod': 'CBraMod', 'lseqsleepnet': 'L-SeqSleepNet', 'ddtf-gl': 'dDTF-GL',
         'ddtf-gl-plus': 'dDTF-GL+'}
PROTO = {'kfold': 'K-fold', 'loso': 'LOSO'}


def head(ds):
    return 'kappa' if ds == 'SleepEDF' else 'accuracy' if ds.startswith('STEW') else 'balanced_acc'


def p_str(p):
    return '–' if p is None or np.isnan(p) else ('p < 0.001' if p < 0.001 else f'p = {p:.3f}')


def main():
    results, runs = [], []
    for d in sys.argv[1:]:
        results += json.load(open(os.path.join(d, 'results.json')))
        runs += json.load(open(os.path.join(d, 'runs.json')))
    res = {(r['dataset'], r['protocol'], r['model']): r for r in results if r.get('pooled')}
    per_run = {}
    for r in runs:
        per_run.setdefault((r['dataset'], r['protocol'], r['model']), {})[(r['seed'], r['fold'])] = r['metrics']
    summary = {}
    for ds in ORDER:
        for proto in ('kfold', 'loso'):
            rows = [r for (d, p, m), r in res.items() if d == ds and p == proto]
            if not rows:
                continue
            h = head(ds)
            rows.sort(key=lambda r: -r['pooled'][h][0])
            best = rows[0]
            print(f'\n### {LABEL.get(ds, ds)}, {PROTO[proto]} ({h.replace("_", " ")}, pooled over folds)\n')
            print('| Rank | Model | Score | SD over seeds | Folds × seeds | vs. best (Wilcoxon) |')
            print('|---|---|---|---|---|---|')
            for i, r in enumerate(rows):
                p = None
                if r is not best:
                    if proto == 'loso':
                        a, b = best.get('subject_accuracy', {}), r.get('subject_accuracy', {})
                        common = sorted(set(a) & set(b))
                        if len(common) > 5:
                            x, y = np.array([a[s] for s in common]), np.array([b[s] for s in common])
                            p = wilcoxon(x, y).pvalue if np.any(x != y) else 1.0
                    else:
                        a, b = per_run.get((ds, proto, best['model']), {}), per_run.get((ds, proto, r['model']), {})
                        common = sorted(set(a) & set(b))
                        if len(common) > 5:
                            x, y = np.array([a[k][h] for k in common]), np.array([b[k][h] for k in common])
                            p = wilcoxon(x, y).pvalue if np.any(x != y) else 1.0
                sc, sd = r['pooled'][h]
                name = MODEL.get(r['model'], r['model'])
                name = f'**{name}**' if r['model'].startswith('ddtf') else name
                print(f"| {i + 1} | {name} | {sc:.4f} | {'–' if sd is None else f'{sd:.4f}'} | {r['n_folds']} × {len(r['seeds_complete'])} | "
                      f"{'best' if r is best else p_str(p)} |")
                summary[(ds, proto, r['model'])] = (sc, i + 1, len(rows), best['model'], best['pooled'][h][0], p)
    print('\n### dDTF-GL under each protocol\n')
    print('| Dataset | Metric | dDTF-GL, K-fold (rank) | dDTF-GL, LOSO (rank) | dDTF-GL+, K-fold (rank) | dDTF-GL+, LOSO (rank) | Best other, K-fold | Best other, LOSO |')
    print('|---|---|---|---|---|---|---|---|')
    for ds in ORDER:
        cells = []
        for m in ('ddtf-gl', 'ddtf-gl-plus'):
            for proto in ('kfold', 'loso'):
                s = summary.get((ds, proto, m))
                cells.append(f'{s[0]:.4f} ({s[1]}/{s[2]})' if s else '…')
        others = []
        for proto in ('kfold', 'loso'):
            cand = [(v[0], k[2]) for k, v in summary.items() if k[0] == ds and k[1] == proto and not k[2].startswith('ddtf')]
            others.append(f'{MODEL.get(max(cand)[1], max(cand)[1])} {max(cand)[0]:.4f}' if cand else '…')
        if any(c != '…' for c in cells):
            print(f'| {LABEL.get(ds, ds)} | {head(ds).replace("_", " ")} | ' + ' | '.join(cells + others) + ' |')


if __name__ == '__main__':
    main()
