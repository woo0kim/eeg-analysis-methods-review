"""Test scores of the registered finals (results/finals.json) next to the committed dDTF-GL / dDTF-GL+ runs (results/baselines.json).

  python fs_report.py [label ...]

Each target is scored with the metric its baseline row was scored with (balanced accuracy on the CBraMod datasets and SEED, accuracy
pooled over the seven folds on STEW, kappa over all test epochs on SleepEDF), seeds 0-4. p = Welch t-test over the five seeds.
Writes results/report.json.
"""
import sys

import numpy as np
from scipy.stats import ttest_ind

from fs_common import load, save, test_scores

base = load('baselines.json')
finals = load('finals.json', {})
labels = sys.argv[1:] or list(finals)
rep = load('report.json', {})
for lab in labels:
    f = finals[lab]
    rep[lab] = dict(feat=f['feat'], chain=f['chain'], norm=f['norm'], targets={})
    print(f'== {lab}: {f["feat"]}  chain {f["chain"]}  norm {f["norm"]}')
    for t in f['targets']:
        metric = base[t]['ddtf-gl']['metric']
        try:
            v = test_scores(t, f['feat'], f['chain'], f['norm'], metric)
        except FileNotFoundError as e:
            print(f'  {t:17s} missing ({e.filename})')
            continue
        row = dict(metric=metric, per_seed=v, mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)))
        for b in ('ddtf-gl', 'ddtf-gl-plus'):
            bv = base[t][b]['per_seed']
            row[f'delta_{b}'] = row['mean'] - float(np.mean(bv))
            row[f'p_{b}'] = float(ttest_ind(v, bv, equal_var=False).pvalue)
        rep[lab]['targets'][t] = row
        print(f'  {t:17s} {metric:12s} {row["mean"]:.4f} ± {row["sd"]:.4f}   vs GL {row["delta_ddtf-gl"]:+.4f} (p {row["p_ddtf-gl"]:.1e})'
              f'   vs GL+ {row["delta_ddtf-gl-plus"]:+.4f} (p {row["p_ddtf-gl-plus"]:.1e})')
save('report.json', rep)
