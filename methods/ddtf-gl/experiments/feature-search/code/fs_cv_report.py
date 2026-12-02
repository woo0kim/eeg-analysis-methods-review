"""The new dDTF-GL settings (fs_cv.py) ranked with every model of the subject-cv experiments under subject K-fold, with the repository's
own tools: tools/folds/collect.py over every model's exported subject-cv runs, STEW's K-fold runs (link_stew_kfold.py) and the runs in
../logs/*/cv, then tools/folds/summary_tables.py's ranking (mean over seeds of the score pooled over folds) and Wilcoxon tests (over the
(seed, fold) runs both models have). The repository's tables and SUMMARY.md are not touched.

  python fs_cv_report.py      -> ../results/cv.json, ../results/cv.txt
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
REPO = os.path.abspath(os.path.join(EXP, '../../../..'))
FOLDS = os.path.join(REPO, 'tools/folds')
RES = os.environ.get('FS_RESULTS', os.path.join(EXP, 'results'))
sys.path.insert(0, FOLDS)
import summary_tables as st  # noqa: E402

NEW = {'ddtf-gl-shared': 'dDTF-GL, shared set', 'ddtf-gl-pd': 'dDTF-GL, per dataset'}
st.MODELS = st.MODELS + list(NEW)
st.MLABEL.update(NEW)
st.GROUP.update({m: '' for m in NEW})
TARGETS = ['BCIC-IV-2a', 'PhysioNet-MI', 'Mumtaz2016', 'MentalArithmetic', 'STEW-rest', 'SleepEDF', 'SEED']   # what the new settings ran

tmp = tempfile.mkdtemp(prefix='fs_cv_')
stew, col = os.path.join(tmp, 'stewk'), os.path.join(tmp, 'collect')
subprocess.run([sys.executable, os.path.join(FOLDS, 'link_stew_kfold.py'), stew], check=True, stdout=subprocess.DEVNULL)
cv = [d for d in (os.path.join(EXP, 'logs', t, 'cv') for t in TARGETS) if os.path.isdir(d)]
exported = sorted(os.path.join(REPO, 'methods', m, 'experiments/subject-cv/logs/runs') for m in os.listdir(os.path.join(REPO, 'methods'))
                  if os.path.isdir(os.path.join(REPO, 'methods', m, 'experiments/subject-cv/logs/runs')))
subprocess.run([sys.executable, os.path.join(FOLDS, 'collect.py'), '--out', col] + exported + [stew] + cv, check=True,
               stdout=subprocess.DEVNULL)
T = st.Tables(col)

out, L = {'datasets': {}}, []
L.append('Subject K-fold (tools/folds; seeds 0-2, Sleep-EDF-78 seed 0, STEW seeds 0-4): score pooled over the folds of a seed, mean +- SD')
L.append('over seeds; rank among the models run on the same folds; Wilcoxon p against the best over the (seed, fold) runs both have.')
L.append('a: fewer seeds than the protocol\'s (runs of other models still going). New: ' + ', '.join(f'{m} = {lab}' for m, lab in NEW.items()))
for ds in TARGETS:
    rows = st.ranked(ds, 'kfold', T.res)
    if not rows:
        continue
    best = rows[0]
    h = st.head(ds)
    L.append('')
    L.append(f'{st.DLABEL[ds]} ({h}, n = {len(rows)})')
    recs = []
    for i, r in enumerate(rows, 1):
        p = None if r is best else st.p_value(ds, 'kfold', r, best, T.per_run)
        v = r['pooled'][h]
        rec = dict(model=r['model'], label=st.MLABEL.get(r['model'], r['model']), score=v[0], sd=v[1], rank=i, n=len(rows), p=p,
                   partial=st.partial(r, ds, 'kfold'), seeds=r['seeds_complete'])
        recs.append(rec)
        mark = ' <-' if r['model'] in NEW else ''
        sd = '' if v[1] is None else f' +- {v[1]:.4f}'
        L.append(f"{i:3d}. {rec['label']:24s} {v[0]:.4f}{sd}{' a' if rec['partial'] else ''}  {st.fmt_p(p) if p is not None else 'best' if r is best else '-'}{mark}")
    out['datasets'][ds] = dict(metric=h, rows=recs)

# mean rank over the datasets every new setting ran
ranks = {}
for ds, d in out['datasets'].items():
    for r in d['rows']:
        ranks.setdefault(r['model'], {})[ds] = r['rank']
full = {m: v for m, v in ranks.items() if set(v) == set(out['datasets'])}
mean_rank = sorted((float(np.mean(list(v.values()))), m) for m, v in full.items())
out['mean_rank'] = [dict(model=m, label=st.MLABEL.get(m, m), mean_rank=mr, ranks=ranks[m]) for mr, m in mean_rank]
L.append('')
L.append(f'Mean rank over the {len(out["datasets"])} datasets (models ranked on all of them):')
for mr, m in mean_rank:
    L.append(f'  {st.MLABEL.get(m, m):24s} {mr:.2f}  ' + ' '.join(f'{ranks[m][d]}' for d in out['datasets']))
json.dump(out, open(os.path.join(RES, 'cv.json'), 'w'), indent=1)
open(os.path.join(RES, 'cv.txt'), 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
