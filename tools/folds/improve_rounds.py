"""Every number of the 2026-12-08..10 improvement rounds on the two settings where dDTF-GL stayed below the top three (BCI-IV-2a,
Sleep-EDF-78), for SUMMARY.md and the 2026-12-10 report and deck: methods/ddtf-gl/experiments/feature-search/code/fs_improve2.py
(round 2: new bands, physiology features, the second stage; round 3, BCI-IV-2a: time-resolved filter-bank CSP, sub-windows;
round 4, BCI-IV-2a: xDAWN time-locked waveform, mirror augmentation, shrinkage LDA) and
fs_stage2.py (Sleep-EDF-78: the second stage over longer context).

For every candidate (trained on the training subjects, as every network; and on training + validation, a side result): the subject
K-fold score pooled over the folds (mean over seeds), the change and Wilcoxon p against the round's base over the (seed, fold) runs,
the rank alone with the other methods and p against each of them; what each fold chose on its non-test subjects; the per-class recall
of the base and of the chosen models on the test subjects (Sleep-EDF-78); and the validation-subject recall of the previous best
setting, the diagnosis the new features were designed from.

  python tools/folds/improve_rounds.py [<collected dir, default tools/folds/results>]     -> <collected dir>/improve_rounds.json
"""
import collections
import glob
import json
import os
import sys

import numpy as np
from sklearn.metrics import confusion_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summary_tables as st  # noqa: E402
from collect import CLASSES, load, metrics  # noqa: E402

FS = os.path.normpath(os.path.join(HERE, '../../methods/ddtf-gl/experiments/feature-search'))
LABEL = {'base': 'per-dataset set', 'slb': '+ sleep bands', 'slp': '+ sleep physiology', 'slb+slp': '+ sleep bands + physiology',
         'stk10': '+ second stage (±10 epochs)', 'slb+slp+stk10': '+ sleep bands + physiology + second stage (±10)',
         'mib': '+ narrow mu / beta bands', 'mip': '+ motor-imagery physiology', 'mib+mip': '+ narrow bands + physiology',
         'tcsp': '+ time-resolved filter-bank CSP', 'crop5': '5 overlapping 3-s sub-windows',
         'xdn': '+ xDAWN time-locked waveform', 'mirror': '+ mirrored training trials (augmentation)',
         'xdn+mirror': '+ xDAWN waveform + mirrored training trials', 'lda': 'shrinkage-LDA final classifier',
         'L10': 'second stage ±10 epochs, inside the 20-epoch sequence', 'L50': 'second stage ±50 epochs, across the recording',
         'L100': 'second stage ±100 epochs, across the recording'}
NAMES = {'BCIC-IV-2a': ['left hand', 'right hand', 'feet', 'tongue'], 'SleepEDF': ['W', 'N1', 'N2', 'N3', 'REM']}


def run_dir(ds, rnd, k, name, tag, s):
    if rnd == 'L':
        K = int(name[1:])
        d = 'slb+slp+stk10' + ('' if K == 10 else f'+L{K}')
        return os.path.join(FS, 'logs', ds, 'improve2', f'fold{k:03d}', f'{d}{tag}__s{s}')
    return os.path.join(FS, 'logs', ds, f'improve{rnd}', f'fold{k:03d}', f'{name}{tag}__s{s}')


def candidate(ds, rnd, folds, seeds, name, tag):
    per_seed, per_run, ys, ps = [], {}, [], []
    for s in seeds:
        sy, sp = [], []
        for k in folds:
            got = load(run_dir(ds, rnd, k, name, tag, s), 'ddtf-gl-x')
            if got is None:
                return None
            sy.append(got[0]), sp.append(got[1])
            per_run[(s, k)] = metrics(got[0], got[1], None, CLASSES[ds])
        per_seed.append(metrics(np.concatenate(sy), np.concatenate(sp), None, CLASSES[ds])[st.head(ds)])
        if s == seeds[0]:
            ys, ps = np.concatenate(sy), np.concatenate(sp)
    cm = confusion_matrix(ys, ps, labels=list(range(len(NAMES[ds]))))
    return dict(model=f'{rnd}:{name}{tag}', pooled={st.head(ds): [float(np.mean(per_seed))]}, seeds_complete=list(seeds),
                recall={n: float(cm[i, i] / max(cm[i].sum(), 1)) for i, n in enumerate(NAMES[ds])},
                runs={f'{s}_{k}': float(v[st.head(ds)]) for (s, k), v in per_run.items()}), per_run


def main():
    col = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'results')
    t = st.Tables(col)
    per = {}
    for r in json.load(open(os.path.join(col, 'runs.json'))):
        per.setdefault((r['dataset'], r['protocol'], r['model']), {})[(r['seed'], r['fold'])] = r['metrics']
    out = {}
    for ds, rounds in (('SleepEDF', ('2', 'L')), ('BCIC-IV-2a', ('2', '3', '4'))):
        h = st.head(ds)
        others = [r for r in st.ranked(ds, 'kfold', t.res) if not r['model'].startswith('ddtf')]
        prev = t.res[(ds, 'kfold', {'SleepEDF': 'ddtf-gl-pdx', 'BCIC-IV-2a': 'ddtf-gl-pd'}[ds])]
        D = dict(metric=h, networks=[dict(model=o['model'], label=st.MLABEL[o['model']], score=o['pooled'][h][0],
                                         runs={f'{s}_{k}': float(v[h]) for (s, k), v in per.get((ds, 'kfold', o['model']), {}).items()})
                                    for o in others], rounds={})
        rows = sorted(others + [prev], key=lambda x: -x['pooled'][h][0])
        D['previous'] = dict(model=prev['model'], score=prev['pooled'][h][0], rank=[rows.index(prev) + 1, len(rows)],
                             runs={f'{s}_{k}': float(v[h]) for (s, k), v in per.get((ds, 'kfold', prev['model']), {}).items()},
                             p_top={o['model']: st.p_value(ds, 'kfold', prev, o, per) for o in others})
        for rnd in rounds:
            if rnd == 'L':
                rec = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(FS, 'results', 'improve2L', f'{ds}__fold*.json')))]
                cands, chosen = ['L10', 'L50', 'L100'], collections.Counter(f'L{r["selected"]}' for r in rec)
                inner = {r['outer_fold']: {f'L{k}': v['score'] for k, v in r['inner'].items()} for r in rec}
            else:
                rec = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(FS, 'results', f'improve{rnd}', f'{ds}__fold*.json')))]
                cands, chosen = [c['name'] for c in rec[0]['candidates']], collections.Counter(r['selected'] for r in rec)
                inner = {r['outer_fold']: {k: v['score'] for k, v in r['inner'].items()} for r in rec}
            rec = [r for r in rec if r.get('finished')]
            folds = sorted(r['outer_fold'] for r in rec)
            seeds = [0] if ds == 'SleepEDF' else [0, 1, 2]
            res = {}
            for c in cands:
                for tag in ('', '__tv'):
                    got = candidate(ds, rnd, folds, seeds, c, tag)
                    if got:
                        res[(c, tag)], per[(ds, 'kfold', got[0]['model'])] = got
            base = res[(cands[0], '')]
            crow = []
            for (c, tag), r in res.items():
                rows = sorted(others + [r], key=lambda x: -x['pooled'][h][0])
                crow.append(dict(name=c, label=LABEL[c], trainval=bool(tag), score=r['pooled'][h][0],
                                 change=r['pooled'][h][0] - base['pooled'][h][0],
                                 p_base=None if (c, tag) == (cands[0], '') else st.p_value(ds, 'kfold', base, r, per),
                                 rank=[rows.index(r) + 1, len(rows)], recall=r['recall'], runs=r['runs'],
                                 p_top={o['model']: st.p_value(ds, 'kfold', r, o, per) for o in others}))
            D['rounds'][rnd] = dict(folds=len(folds), seeds=seeds, chosen=dict(chosen), inner=inner, candidates=crow)
        cm = confusion_matrix(*[np.concatenate(v) for v in zip(*[
            (np.load(f)['y_val'].astype(int), np.load(f)['pred_val'].astype(int))
            for f in sorted(glob.glob(os.path.join(FS, 'logs', ds, 'cv', f'{ds}__kfold__fold*__{prev["model"]}__s*', 'test_preds.npz')))])])
        D['val_recall_previous'] = {n: float(cm[i, i] / cm[i].sum()) for i, n in enumerate(NAMES[ds])}
        D['val_confusion_previous'] = cm.tolist()
        out[ds] = D
    json.dump(out, open(os.path.join(col, 'improve_rounds.json'), 'w'), indent=1)
    for ds, D in out.items():
        print(st.SHORT[ds], 'previous', round(D['previous']['score'], 4), D['previous']['rank'])
        for rnd, R in D['rounds'].items():
            print(' round', rnd, 'chosen', R['chosen'])
            for c in R['candidates']:
                if not c['trainval']:
                    print(f"   {c['name']:15} {c['score']:.4f} ({c['change']:+.4f}, p={c['p_base']}) rank {c['rank']}")


if __name__ == '__main__':
    main()
