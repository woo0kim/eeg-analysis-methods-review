"""The second improvement round of the dDTF-GL settings below the top three (methods/ddtf-gl/experiments/feature-search/code/
fs_improve2.py): for each target whose folds are all in, what each fold chose, and every candidate's subject K-fold score trained on
the training subjects only (as every network) and on the training and validation subjects (side result), with the change and Wilcoxon
p against the base (the per-dataset set; Sleep-EDF-78 with the +/-2-epoch context) over the (seed, fold) runs and the rank alone with
the other methods. Every candidate ran on every fold; only the inner-CV choice is the model (ddtf-gl-pdx2), the rest is an ablation.

  python tools/folds/improve2_summary.py [<collected dir, default tools/folds/results>] [<round: 2 (default) | 3>]
Reads methods/ddtf-gl/experiments/feature-search/{results/improve<round>, logs/<target>/improve<round>} and the collected results
(the other methods); writes <collected dir>/improve<round>.json. Round 3 (BCI-IV-2a): time-resolved filter-bank CSP and sub-windows.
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


def candidate(ds, folds, seeds, name, tag, rnd=2):
    """A result dict and per-run metrics for one candidate (tag '' = training subjects only, '__tv' = training + validation)."""
    per_seed, per_run = [], {}
    for s in seeds:
        ys, ps = [], []
        for k in folds:
            got = load(os.path.join(FS, 'logs', ds, f'improve{rnd}', f'fold{k:03d}', f'{name}{tag}__s{s}'), 'ddtf-gl-x')
            if got is None:
                return None, None
            ys.append(got[0]), ps.append(got[1])
            per_run[(s, k)] = metrics(got[0], got[1], None, CLASSES[ds])
        per_seed.append(metrics(np.concatenate(ys), np.concatenate(ps), None, CLASSES[ds])[st.head(ds)])
    model = f'{name}{tag}'
    return dict(model=model, pooled={st.head(ds): [float(np.mean(per_seed))]}, seeds_complete=list(seeds)), per_run


def main():
    col = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'results')
    rnd = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    t = st.Tables(col)
    out = {}
    for ds in ('BCIC-IV-2a', 'SleepEDF'):
        rec = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(FS, 'results', f'improve{rnd}', f'{ds}__fold*.json')))]
        if not rec:
            continue
        rec = [r for r in rec if r.get('finished')]
        K = len(json.load(open(os.path.join(HERE, f'{ds}.json')))['kfold'])
        if len(rec) < K:
            out[ds] = dict(status=f'{len(rec)} of {K} folds')
            continue
        h, folds = st.head(ds), [r['outer_fold'] for r in rec]
        seeds = sorted({int(s) for r in rec for v in r['final'].values() for s in v})
        others = [x for x in st.ranked(ds, 'kfold', t.res) if not x['model'].startswith('ddtf')]

        def alone(r):
            rows = sorted(others + [r], key=lambda y: -y['pooled'][h][0])
            return [rows.index(r) + 1, len(rows)]
        per_run = {}
        res = {}
        for c in rec[0]['candidates']:
            for tag in ('', '__tv'):
                r, pr = candidate(ds, folds, seeds, c['name'], tag, rnd)
                if r:
                    res[r['model']] = r
                    per_run[(ds, 'kfold', r['model'])] = pr
        base = res['base']
        rows = []
        for m, r in res.items():
            p = None if m == 'base' else st.p_value(ds, 'kfold', base, r, per_run)
            rows.append(dict(candidate=m.replace('__tv', ''), trainval=m.endswith('__tv'), score=r['pooled'][h][0],
                             change=r['pooled'][h][0] - base['pooled'][h][0], p_vs_base=p, rank_alone=alone(r)))
        out[ds] = dict(metric=h, folds=len(rec), seeds=seeds, chosen=dict(collections.Counter(r['selected'] for r in rec)),
                       inner={r['outer_fold']: r['inner'] for r in rec}, candidates=rows)
        print(st.SHORT[ds], 'chosen', out[ds]['chosen'])
        for x in sorted(rows, key=lambda x: (x['trainval'], -x['score'])):
            print(f"  {x['candidate']:16} {'train+val' if x['trainval'] else 'train    '} {x['score']:.4f} ({x['change']:+.4f}, "
                  f"p={'–' if x['p_vs_base'] is None else round(x['p_vs_base'], 3)}) rank alone {x['rank_alone'][0]}/{x['rank_alone'][1]}")
    json.dump(out, open(os.path.join(col, f'improve{rnd}.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
