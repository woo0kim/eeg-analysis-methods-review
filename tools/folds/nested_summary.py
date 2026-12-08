"""The nested search's selections (methods/ddtf-gl/experiments/feature-search/code/fs_nested.py: strict, no threshold, all blocks) and the
cost-aware choices (fs_cheap.py: 0.002, 0) on the datasets where every fold is in: score, rank alone with the other methods, Wilcoxon
p against the best dDTF-GL variant (best rank alone, then fewer FLOPs) and FLOPs per sample (mean over the folds' own configurations,
fs_flops.py). A dataset still running is listed as such.

  python tools/folds/nested_summary.py [<collected dir, default tools/folds/results>]
Reads the collected results (collect.py over the feature search's logs) and the runs' metrics; writes <collected dir>/nested_summary.json.
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summary_tables as st  # noqa: E402

FS = os.path.normpath(os.path.join(HERE, '../../methods/ddtf-gl/experiments/feature-search'))
sys.path.insert(0, os.path.join(FS, 'code'))
from fs_flops import PIPE, classifier, features  # noqa: E402

NM = ['ddtf-gl-nested', 'ddtf-gl-nested-g0', 'ddtf-gl-nested-all', 'ddtf-gl-nested-cheap', 'ddtf-gl-nested-cheap-tight']
LABEL = {'ddtf-gl-nested': 'nested', 'ddtf-gl-nested-g0': 'nested, no threshold', 'ddtf-gl-nested-all': 'nested, all blocks',
         'ddtf-gl-nested-cheap': 'cost-aware (0.002)', 'ddtf-gl-nested-cheap-tight': 'cost-aware (0)'}


def mflops(ds, m):
    v = []
    for f in sorted(glob.glob(os.path.join(FS, 'logs', ds, 'cv', f'{ds}__kfold__fold*__{m}__s0', 'metrics.json'))):
        x = json.load(open(f))
        gens = [g for g in (x.get('gen') or '').split(',') if g]
        v.append((sum(features(PIPE[ds], x['feat'].split('+'), gens).values()) + classifier(x)[0]) / 1e6)
    return sum(v) / len(v) if v else None


def main():
    col = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'results')
    t = st.Tables(col)
    raw = {(r['dataset'], r['protocol'], r['model']): r for r in json.load(open(os.path.join(col, 'results.json'))) if r['model'] in NM}
    per = {}
    for r in json.load(open(os.path.join(col, 'runs.json'))):
        if r['model'] in NM:
            per.setdefault((r['dataset'], r['protocol'], r['model']), {})[(r['seed'], r['fold'])] = r['metrics']
    out = {}
    for ds in st.DATASETS:
        h = st.head(ds)
        bc = st.cheapest_same_rank(t, ds)
        rows = {}
        for m in NM:
            r = raw.get((ds, 'kfold', m))
            if not r or not r.get('pooled') or st.partial(r, ds, 'kfold'):
                continue
            others = [x for x in st.ranked(ds, 'kfold', t.res) if not x['model'].startswith('ddtf')]
            allr = sorted(others + [r], key=lambda y: -y['pooled'][h][0])
            p = None
            if bc:
                b = bc[0][5]
                t.per_run[(ds, 'kfold', m)] = per.get((ds, 'kfold', m), {})
                p = st.p_value(ds, 'kfold', b, r, t.per_run)
            rows[m] = dict(label=LABEL[m], score=r['pooled'][h][0], rank=[allr.index(r) + 1, len(allr)], mflops=mflops(ds, m), p_vs_best=p)
        out[ds] = dict(metric=h, complete=len(rows) == len(NM), rows=rows,
                       best=dict(model=bc[0][2], score=bc[0][3], rank=[bc[0][0], bc[0][1]], mflops=bc[0][4]) if bc else None)
    json.dump(out, open(os.path.join(col, 'nested_summary.json'), 'w'), indent=1)
    for ds, v in out.items():
        print(st.SHORT[ds], 'complete' if v['complete'] else f"{len(v['rows'])}/{len(NM)} selections", {LABEL[m]: round(r['score'], 3) for m, r in v['rows'].items()})


if __name__ == '__main__':
    main()
