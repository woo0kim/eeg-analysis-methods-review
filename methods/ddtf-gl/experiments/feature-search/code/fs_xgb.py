"""XGBoost tuning for the dDTF-GL settings below the top three (added 2026-12-07, at the user's request): BCI-IV-2a (the shared set and the
per-dataset set, tied at fifth alone with the other methods) and Sleep-EDF-78 (the per-dataset set with the ±2-epoch context, fifth).

The features, projections and feature counts of each base stay as they are; only the XGBoost classifier changes. Candidates, fixed before
any run (the random ones drawn once with a pinned seed):
  base    the base's own subject K-fold run, unchanged (no early stopping)
  es      the base chain's depth, learning rate 0.03, up to 3,000 trees with early stopping (100 rounds) on the fold's validation subjects
  r00-15  16 settings drawn from max_depth {3, 4, 6, 8}, min_child_weight {1, 5, 20}, subsample {0.6, 0.8, 1.0}, colsample_bytree
          {0.3, 0.5, 0.8}, reg_lambda {1, 5, 20}, class weights {none, balanced}; learning rate 0.03, up to 3,000 trees, early stopping
          as above
Selection, as the networks choose their epoch: for each fold and seed, the candidate with the best κ on the fold's validation subjects
(the networks' checkpoint metric; ties: the earlier candidate). The test subjects are never used to stop or to choose. The chosen
run's test predictions are the model's; every candidate's test score is kept as an ablation, never a selection.

  python fs_xgb.py --model ddtf-gl-shared-xgb|ddtf-gl-pd-xgb|ddtf-gl-pdx-xgb --outer K [--workers 5] [--threads 4]
Writes $FS_RESULTS/xgbtune/<model>__fold<K>.json, the candidates' runs $FS_RUNS/<target>/xgbtune/<model>/fold<K>/<candidate>__s<seed>/
and the chosen ones $FS_RUNS/<target>/cv/<target>__kfold__fold<K>__<model>__s<seed>/ (collect.py's names). Re-running skips every run
that exists.
"""
import argparse
import itertools
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.metrics import cohen_kappa_score

from fs_common import RESULTS, RUNS, canon, run
from fs_cv import cv_dir
from fs_nested import kfold_seeds

HERE = os.path.dirname(os.path.abspath(__file__))
FIN = json.load(open(os.path.join(HERE, '../results/finals.json')))
BASES = {'ddtf-gl-shared-xgb': ('BCIC-IV-2a', 'ddtf-gl-shared', 'univ_greedy3', ''),
         'ddtf-gl-pd-xgb': ('BCIC-IV-2a', 'ddtf-gl-pd', 'pd_full_BCIC-IV-2a', ''),
         'ddtf-gl-pdx-xgb': ('SleepEDF', 'ddtf-gl-pdx', 'pd_full_SleepEDF', 'ctx2')}
COMMON = dict(learning_rate=0.03, n_estimators=3000, early_stopping_rounds=100)
GRID = dict(max_depth=[3, 4, 6, 8], min_child_weight=[1, 5, 20], subsample=[0.6, 0.8, 1.0], colsample_bytree=[0.3, 0.5, 0.8],
            reg_lambda=[1, 5, 20], class_weight=[None, 'balanced'])
FILES = ('metrics.json', 'test_preds.npz', 'log.txt')


def candidates(chain):
    depth = int(dict(kv.split('=') for kv in chain.split(';'))['depth'])
    combos = list(itertools.product(*GRID.values()))
    idx = np.random.default_rng(20261207).choice(len(combos), 16, replace=False)
    out = [('base', None), ('es', dict(COMMON, max_depth=depth))]
    for i, j in enumerate(sorted(idx)):
        d = dict(zip(GRID, combos[j]))
        if d['class_weight'] is None:
            d.pop('class_weight')
        out.append((f'r{i:02d}', dict(COMMON, **d)))
    return out


def scores(d):
    z = np.load(os.path.join(d, 'test_preds.npz'))
    m = json.load(open(os.path.join(d, 'metrics.json')))
    return (float(cohen_kappa_score(z['y_val'].astype(int), z['pred_val'].astype(int))),
            float(cohen_kappa_score(z['y'].astype(int), z['pred'].astype(int))), m.get('best_iteration'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=list(BASES))
    ap.add_argument('--outer', type=int, required=True)
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args()
    target, base, cfg, gen = BASES[a.model]
    feat, chain = canon(FIN[cfg]['feat']), FIN[cfg]['chain']
    cands = candidates(chain)
    seeds = kfold_seeds(target)
    root = os.path.join(RUNS, target, 'xgbtune', a.model, f'fold{a.outer:03d}')
    pool = ThreadPoolExecutor(a.workers)
    futs = [pool.submit(run, target, feat, chain, 'none', a.outer, s, a.threads, True, 'kfold', os.path.join(root, f'{name}__s{s}'), None,
                        gen or None, x) for s in seeds for name, x in cands if x is not None]
    for fu in futs:
        fu.result()
    out = dict(model=a.model, target=target, base=base, outer_fold=a.outer, feat=feat, chain=chain, gen=gen, selection='validation κ',
               candidates={name: x for name, x in cands}, per_seed={}, started=time.strftime('%Y-%m-%dT%H:%M:%S'))
    for s in seeds:
        res = {}
        for name, x in cands:
            d = cv_dir(target, base, a.outer, s) if x is None else os.path.join(root, f'{name}__s{s}')
            if os.path.exists(os.path.join(d, 'metrics.json')):
                v, te, bi = scores(d)
                res[name] = dict(val_kappa=v, test_kappa=te, best_iteration=bi, dir=d)
        order = [n for n, _ in cands]
        ch = max(res, key=lambda n: (res[n]['val_kappa'], -order.index(n)))
        dst = cv_dir(target, a.model, a.outer, s)
        if not os.path.exists(os.path.join(dst, 'metrics.json')):
            os.makedirs(dst, exist_ok=True)
            for f in FILES:
                if os.path.exists(os.path.join(res[ch]['dir'], f)):
                    shutil.copy2(os.path.join(res[ch]['dir'], f), os.path.join(dst, f))
            open(os.path.join(dst, 'source.txt'), 'w').write(f'candidate {ch}, chosen by validation κ: {res[ch]["dir"]}\n')
        out['per_seed'][str(s)] = dict(chosen=ch, candidates={n: {k: v for k, v in r.items() if k != 'dir'} for n, r in res.items()})
        print(f'{a.model} fold {a.outer} seed {s}: chose {ch} (validation κ {res[ch]["val_kappa"]:.4f}; base '
              f'{res["base"]["val_kappa"]:.4f})', flush=True)
    out['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    op = os.path.join(RESULTS, 'xgbtune', f'{a.model}__fold{a.outer:03d}.json')
    os.makedirs(os.path.dirname(op), exist_ok=True)
    json.dump(out, open(op + '.tmp', 'w'), indent=1)
    os.replace(op + '.tmp', op)


if __name__ == '__main__':
    main()
