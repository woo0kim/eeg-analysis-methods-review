"""Per-seed test scores of dDTF-GL and dDTF-GL+ from the repository's committed run logs (read only), scored exactly as
fs_common.test_scores scores the new runs (STEW: pooled over the 7 test folds).  python fs_baselines.py <repo root> <out.json>"""
import json, os, sys
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score
EXP = 'methods/ddtf-gl/experiments'
SPEC = {   # target -> (experiment, run name per variant, fold and seed, metric)
    'BCIC-IV-2a': ('cbramod-splits', lambda v, f, s: f'BCIC-IV-2a__{v}__s{s}', [None], 'balanced_acc'),
    'PhysioNet-MI': ('cbramod-splits', lambda v, f, s: f'PhysioNet-MI__{v}__s{s}', [None], 'balanced_acc'),
    'Mumtaz2016': ('cbramod-splits', lambda v, f, s: f'Mumtaz2016__{v}__s{s}', [None], 'balanced_acc'),
    'MentalArithmetic': ('cbramod-splits', lambda v, f, s: f'MentalArithmetic__{v}__s{s}', [None], 'balanced_acc'),
    'STEW-rest': ('stew-cbramod-pipeline', lambda v, f, s: f'rest-task__fold{f}__{v}__s{s}', list(range(7)), 'accuracy'),
    'SleepEDF': ('sleepedf-cbramod-pipeline', lambda v, f, s: f'SleepEDF__{v}__s{s}', [None], 'kappa'),
    'SEED': ('seed-cbramod-pipeline', lambda v, f, s: f'SEED__subject__{v}__s{s}', [None], 'balanced_acc'),
}
M = {'balanced_acc': balanced_accuracy_score, 'accuracy': accuracy_score, 'kappa': cohen_kappa_score}
root, out = sys.argv[1], {}
for t, (exp, name, folds, metric) in SPEC.items():
    for v in ('ddtf-gl', 'ddtf-gl-plus'):
        vals = []
        for s in range(5):
            ys, ps = [], []
            for f in folds:
                z = np.load(os.path.join(root, EXP, exp, 'logs/runs', name(v, f, s), 'test_preds.npz'))
                ys.append(z['y'].astype(int)), ps.append(z['pred'].astype(int))
            vals.append(float(M[metric](np.concatenate(ys), np.concatenate(ps))))
        out.setdefault(t, {})[v] = dict(metric=metric, per_seed=vals, mean=float(np.mean(vals)), sd=float(np.std(vals, ddof=1)))
        print(f'{t:17s} {v:13s} {metric:12s} {np.mean(vals):.4f} ± {np.std(vals, ddof=1):.4f}')
json.dump(out, open(sys.argv[2], 'w'), indent=1)
