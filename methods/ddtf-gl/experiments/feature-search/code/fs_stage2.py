"""A longer second stage for Sleep-EDF-78 (added 2026-12-10, S1 of the plan the user approved on 2026-12-08: borrow what the methods
ranked above dDTF-GL do; L-SeqSleepNet, first among them, models 200 epochs). fs_improve2.py's chosen candidate on every fold,
slb+slp+stk10, ends in a second XGBoost over the first stage's class probabilities of +/-10 epochs inside the 20-epoch sequence the
other sleep networks see. Here only that second stage changes; the first stage's probabilities are the ones each run saved
(stage1_proba.npz: out-of-fold on its training epochs, the full chain's on its validation and test epochs), so nothing else is refitted.

Candidates, fixed before any run: K = 10 inside the 20-epoch sequence (the run as it is), K = 50 and K = 100 inside the recording
(edges repeated, as ctx; +/-100 is the 200-epoch span L-SeqSleepNet sees). The second stage's settings are fs_gen.stack's.
For one outer fold: each K on the candidate's three inner runs (fs_improve2.py's, the fold's non-test subjects), scored by kappa on
the inner predictions pooled over the groups; within TIE (0.001) of the best the lower log loss wins, then the shorter context. The
chosen K's final runs (training subjects only, and training + validation as a side result) are models ddtf-gl-pdx2L / ddtf-gl-pdx2L-tv;
every K's final runs are kept as an ablation (<cand>+L<K>[__tv]__s<seed> next to the candidate's runs).

  python fs_stage2.py --outer K [--cand slb+slp+stk10] [--threads 20]
Writes $FS_RESULTS/improve2L/SleepEDF__fold<K>.json.
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
from sklearn.metrics import cohen_kappa_score, log_loss

from fs_common import ALL_TARGETS, BASE, GL_WORK, RESULTS, RUNS
from fs_cv import cv_dir
from fs_perds import TIE

sys.path.insert(0, BASE)
import protocols  # noqa: E402
from run_gl import scores  # noqa: E402

TARGET, KS, INNER_K = 'SleepEDF', (10, 50, 100), 3


def rec_context(P, rec, K):
    """Each epoch's row followed by the rows of the K epochs before and after it inside its recording (edges repeated)."""
    start = np.r_[0, np.flatnonzero(rec[1:] != rec[:-1]) + 1]
    lens = np.diff(np.r_[start, len(rec)])
    first, ln = np.repeat(start, lens), np.repeat(lens, lens)
    pos = np.arange(len(rec)) - first
    return np.concatenate([P[first + np.clip(pos + o, 0, ln - 1)] for o in range(-K, K + 1)], 1)


def second_stage(d, y, rec, K, seed, threads):
    """Fit the second stage with context K on run d's saved first stage; (proba_val, proba_test, val idx, test idx)."""
    from xgboost import XGBClassifier
    z = np.load(os.path.join(d, 'stage1_proba.npz'))
    P, tr, va, te = z['P'].astype(np.float32), z['train'], z['val'], z['test']
    Z = rec_context(P, rec, K)
    clf = XGBClassifier(max_depth=4, n_estimators=300, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, n_jobs=threads,
                        random_state=seed, tree_method='hist')
    clf.fit(Z[tr], y[tr])
    return clf.predict_proba(Z[va]).astype(np.float32), clf.predict_proba(Z[te]).astype(np.float32), va, te


def write_run(out, y, pv, pt, va, te, note, extra):
    os.makedirs(out, exist_ok=True)
    m = dict(target=TARGET, val=scores(y[va], pv), test=scores(y[te], pt), note=note, **extra)
    json.dump(m, open(os.path.join(out, 'metrics.json'), 'w'), indent=1)
    np.savez_compressed(os.path.join(out, 'test_preds.npz'), y=y[te].astype(np.int8), pred=pt.argmax(1).astype(np.int8),
                        proba=pt.astype(np.float16), y_val=y[va].astype(np.int8), pred_val=pv.argmax(1).astype(np.int8),
                        proba_val=pv.astype(np.float16))


def copy_run(src, dst, note):
    os.makedirs(dst, exist_ok=True)
    for f in ('metrics.json', 'test_preds.npz', 'log.txt'):
        if os.path.exists(os.path.join(src, f)):
            shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
    open(os.path.join(dst, 'source.txt'), 'w').write(note + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--outer', type=int, required=True)
    ap.add_argument('--cand', default='slb+slp+stk10')
    ap.add_argument('--threads', type=int, default=20)
    a = ap.parse_args()
    t0 = time.time()
    t = ALL_TARGETS[TARGET]
    fdir = os.path.join(GL_WORK, 'features', t['dataset'], 'ddtf')
    meta = dict(np.load(os.path.join(fdir, 'meta.npz')))
    rec = np.asarray(meta['rec'])
    y = protocols.splits(t['dataset'], meta, 'kfold', t.get('task'), a.outer, 0)['y']
    root = os.path.join(RUNS, TARGET, 'improve2', f'fold{a.outer:03d}')
    out = dict(target=TARGET, outer_fold=a.outer, candidate=a.cand, contexts=list(KS), tie=TIE, inner={}, started=time.strftime('%Y-%m-%dT%H:%M:%S'))
    for K in KS:                                     # inner: the fold's non-test subjects only
        ys, ps, qs = [], [], []
        for j in range(INNER_K):
            d = os.path.join(root, f'{a.cand}__inner{j}__s0')
            if K == 10:
                z = np.load(os.path.join(d, 'test_preds.npz'))
                yv, pv = z['y_val'].astype(int), z['proba_val'].astype(float)
            else:
                pv, _, va, _ = second_stage(d, y, rec, K, 0, a.threads)
                yv = y[va]
            ys.append(yv), ps.append(pv.argmax(1)), qs.append(pv)
        yy, pp, qq = np.concatenate(ys), np.concatenate(ps), np.clip(np.concatenate(qs), 1e-7, 1)
        out['inner'][K] = dict(score=float(cohen_kappa_score(yy, pp)), logloss=float(log_loss(yy, qq / qq.sum(1, keepdims=True), labels=list(range(5)))))
        print(f'fold {a.outer}: inner K={K} kappa {out["inner"][K]["score"]:.4f} ({time.time() - t0:.0f} s)', flush=True)
    top = max(v['score'] for v in out['inner'].values())
    sel = min((K for K, v in out['inner'].items() if v['score'] >= top - TIE), key=lambda K: (out['inner'][K]['logloss'], K))
    out['selected'] = sel
    out['final'] = {}
    for tag in ('', '__tv'):                         # finals: every K (an ablation), the chosen one is the model
        src = os.path.join(root, f'{a.cand}{tag}__s0')
        for K in KS:
            d = src if K == 10 else os.path.join(root, f'{a.cand}+L{K}{tag}__s0')
            if K != 10 and not os.path.exists(os.path.join(d, 'metrics.json')):
                pv, pt, va, te = second_stage(src, y, rec, K, 0, a.threads)
                write_run(d, y, pv, pt, va, te, f'second stage over +/-{K} epochs of the recording, on {src}\'s first stage',
                          dict(context=K, trainval=bool(tag), first_stage=src))
            out['final'][f'{K}{tag}'] = json.load(open(os.path.join(d, 'metrics.json')))['test']['kappa']
            if K == sel:
                copy_run(d, cv_dir(TARGET, 'ddtf-gl-pdx2L' + ('-tv' if tag else ''), a.outer, 0),
                         f'context +/-{K} chosen by inner CV on the fold\'s non-test subjects: {d}')
        print(f'fold {a.outer}{tag}: final kappa ' + ', '.join(f'K={K} {out["final"][f"{K}{tag}"]:.4f}' for K in KS), flush=True)
    out['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    op = os.path.join(RESULTS, 'improve2L', f'{TARGET}__fold{a.outer:03d}.json')
    os.makedirs(os.path.dirname(op), exist_ok=True)
    json.dump(out, open(op, 'w'), indent=1)
    print(f'fold {a.outer}: chose K={sel}; done in {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
