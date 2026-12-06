"""The per-dataset set's extension (model ddtf-gl-pdx, methods/ddtf-gl/experiments/feature-search/code/fs_improve.py): which candidate
each K-fold fold chose, and every candidate's K-fold score as an ablation (every candidate ran on every fold and seed; only the chosen
one per fold makes up ddtf-gl-pdx, so these scores are never a selection).

  python tools/folds/pdx_ablation.py [<collected dir, default tools/folds/results>]
Reads methods/ddtf-gl/experiments/feature-search/results/improve/<target>__fold<k>.json and logs/<target>/improve/fold<k>/<candidate>__s<seed>/
test_preds.npz; writes <collected dir>/pdx_ablation.json. Scores are pooled as collect.py pools them: a seed's test predictions over its
folds make one score, then the mean over seeds; a candidate missing a fold or seed is reported as incomplete.
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from collect import CLASSES, load, metrics  # noqa: E402

FS = os.path.normpath(os.path.join(HERE, '../../methods/ddtf-gl/experiments/feature-search'))
TARGETS = ('BCIC-IV-2a', 'PhysioNet-MI', 'MentalArithmetic', 'SleepEDF')
SEEDS = {'SleepEDF': [0]}
FOLDS = {'BCIC-IV-2a': 3, 'PhysioNet-MI': 5, 'MentalArithmetic': 5, 'SleepEDF': 10}


def main():
    col = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'results')
    out = {}
    for t in TARGETS:
        recs = {}
        for f in sorted(glob.glob(os.path.join(FS, 'results', 'improve', f'{t}__fold*.json'))):
            r = json.load(open(f))
            recs[r['outer_fold']] = r
        if not recs:
            continue
        cands = [c['name'] for c in next(iter(recs.values()))['candidates']]
        seeds = SEEDS.get(t, [0, 1, 2])
        folds = list(range(FOLDS[t]))
        abl = {}
        for c in cands:
            per_seed, missing = [], []
            for s in seeds:
                ys, ps, ss = [], [], []
                for k in folds:
                    got = load(os.path.join(FS, 'logs', t, 'improve', f'fold{k:03d}', f'{c}__s{s}'), 'ddtf-gl-pdx')
                    if got is None:
                        missing.append((k, s))
                        break
                    y, p, sc, _ = got
                    ys.append(y), ps.append(p), ss.append(sc)
                else:
                    sc = None if any(x is None for x in ss) else np.concatenate(ss)
                    per_seed.append(metrics(np.concatenate(ys), np.concatenate(ps), sc, CLASSES[t]))
            abl[c] = dict(complete=not missing, seeds=len(per_seed),
                          pooled={m: float(np.mean([d[m] for d in per_seed])) for m in per_seed[0]} if per_seed and not missing else None)
        out[t] = dict(candidates=cands, base_blocks=next(iter(recs.values()))['base_blocks'], chain=next(iter(recs.values()))['chain'],
                      selection_metric=next(iter(recs.values()))['metric'],
                      chosen={str(k): r.get('selected') for k, r in sorted(recs.items())},
                      inner={str(k): r.get('inner') for k, r in sorted(recs.items())},
                      finished=sorted(k for k, r in recs.items() if r.get('finished')), n_folds=FOLDS[t], ablation=abl)
    json.dump(out, open(os.path.join(col, 'pdx_ablation.json'), 'w'), indent=1)
    for t, v in out.items():
        print(t, 'chosen', v['chosen'], '| finished', len(v['finished']), '/', v['n_folds'])


if __name__ == '__main__':
    main()
