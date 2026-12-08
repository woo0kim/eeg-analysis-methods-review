"""XGBoost tuning of the dDTF-GL settings below the top three (methods/ddtf-gl/experiments/feature-search/code/fs_xgb.py): each tuned
model against its base, its rank alone with the other methods before and after, the candidates the folds chose, and every candidate's
K-fold score as an ablation (each candidate ran on every fold and seed; only the one chosen on the fold's validation subjects enters the
tuned model, so these test scores are not a selection).

  python tools/folds/xgb_summary.py [<collected dir, default tools/folds/results>]
Reads the collected results (collect.py over the feature search's logs, which hold the tuned models' runs) and
methods/ddtf-gl/experiments/feature-search/{results/xgbtune, logs/<target>/xgbtune}; writes <collected dir>/xgb_tuning.json.
"""
import collections
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summary_tables as st  # noqa: E402
from collect import CLASSES, load, metrics  # noqa: E402

FS = os.path.normpath(os.path.join(HERE, '../../methods/ddtf-gl/experiments/feature-search'))
XM = {'ddtf-gl-shared-xgb': 'ddtf-gl-shared', 'ddtf-gl-pd-xgb': 'ddtf-gl-pd', 'ddtf-gl-pdx-xgb': 'ddtf-gl-pdx'}


def main():
    col = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'results')
    t = st.Tables(col)
    for r in json.load(open(os.path.join(col, 'results.json'))):
        if r['model'] in XM:
            t.res[(r['dataset'], r['protocol'], r['model'])] = r
    for r in json.load(open(os.path.join(col, 'runs.json'))):
        if r['model'] in XM:
            t.per_run.setdefault((r['dataset'], r['protocol'], r['model']), {})[(r['seed'], r['fold'])] = r['metrics']
    out = []
    for m, b in XM.items():
        rec = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(FS, 'results', 'xgbtune', f'{m}__fold*.json')))]
        if not rec:
            continue
        ds = rec[0]['target']
        h = st.head(ds)
        r, rb = t.res.get((ds, 'kfold', m)), t.res.get((ds, 'kfold', b))
        if not (r and r.get('pooled') and rb and rb.get('pooled')):
            continue
        others = [x for x in st.ranked(ds, 'kfold', t.res) if not x['model'].startswith('ddtf')]

        def arank(x):
            rows = sorted(others + [x], key=lambda y: -y['pooled'][h][0])
            return rows.index(x) + 1, len(rows)
        seeds = sorted({int(s) for x in rec for s in x['per_seed']})
        abl = {}
        for c in rec[0]['candidates']:
            per = []
            for s in seeds:
                ys, ps = [], []
                for x in rec:
                    k = x['outer_fold']
                    d = (os.path.join(FS, 'logs', ds, 'cv', f'{ds}__kfold__fold{k:03d}__{b}__s{s}') if c == 'base' else
                         os.path.join(FS, 'logs', ds, 'xgbtune', m, f'fold{k:03d}', f'{c}__s{s}'))
                    got = load(d, 'ddtf-gl-x')
                    if got is None:
                        break
                    ys.append(got[0]), ps.append(got[1])
                else:
                    per.append(metrics(np.concatenate(ys), np.concatenate(ps), None, CLASSES[ds])[h])
            if len(per) == len(seeds):
                abl[c] = float(np.mean(per))
        best = max(abl, key=abl.get)
        out.append(dict(dataset=ds, model=m, base=b, metric=h, base_score=rb['pooled'][h][0], tuned_score=r['pooled'][h][0],
                        p=st.p_value(ds, 'kfold', rb, r, t.per_run), rank_before=arank(rb), rank_after=arank(r),
                        chosen=dict(collections.Counter(d['chosen'] for x in rec for d in x['per_seed'].values())),
                        n_runs=sum(len(x['per_seed']) for x in rec), ablation=abl, best_candidate=[best, abl[best]],
                        candidates=rec[0]['candidates']))
    json.dump(out, open(os.path.join(col, 'xgb_tuning.json'), 'w'), indent=1)
    for o in out:
        print(o['dataset'], o['model'], f"{o['base_score']:.3f} -> {o['tuned_score']:.3f} p={o['p']:.3f}", o['rank_before'], '->',
              o['rank_after'], 'best in hindsight', o['best_candidate'])


if __name__ == '__main__':
    main()
