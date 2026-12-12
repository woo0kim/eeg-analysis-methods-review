"""Shared paths, targets, run bookkeeping and validation scores of the dDTF-GL feature search.

Paths (environment variables): FS_BASE the dDTF-GL code (default ../../../code, methods/ddtf-gl/code), GL_WORK the feature caches of
the other dDTF-GL experiments (read only), FS_WORK the new feature caches, FS_RUNS the run directories (default $FS_WORK/runs; the
committed runs are ../logs), FS_RESULTS the result files (default $FS_WORK/results; the committed ones are ../results).

Targets = the subject-independent protocols dDTF-GL and dDTF-GL+ were scored on (methods/ddtf-gl/code/tune.py), with the same
selection metric (kappa; AUROC for the two binary CBraMod datasets) and SEED's subsampling; one search seed on PhysioNet-MI,
Mumtaz2016, STEW, SleepEDF and SEED, two on BCIC-IV-2a and MentalArithmetic. SEED-V is left out: every model is at chance there
across subjects.
"""
import hashlib
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
from sklearn.metrics import cohen_kappa_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.expanduser(os.environ.get('FS_BASE', os.path.join(HERE, '../../../code')))
GL_WORK = os.path.expanduser(os.environ.get('GL_WORK', '~/repro-gl'))        # existing feature caches, read only
FS_WORK = os.path.expanduser(os.environ.get('FS_WORK', '~/gl-feature-search'))
RUNS = os.path.expanduser(os.environ.get('FS_RUNS', os.path.join(FS_WORK, 'runs')))
RESULTS = os.path.expanduser(os.environ.get('FS_RESULTS', os.path.join(FS_WORK, 'results')))
PY = sys.executable
CB = dict(protocol='cbramod-split', folds=[None])
TARGETS = {
    'BCIC-IV-2a': dict(dataset='BCIC-IV-2a', **CB, seeds=[0, 1], select='kappa', chance=0.0, mi=True),
    'PhysioNet-MI': dict(dataset='PhysioNet-MI', **CB, seeds=[0], select='kappa', chance=0.0, mi=True),
    'Mumtaz2016': dict(dataset='Mumtaz2016', **CB, seeds=[0], select='roc_auc', chance=0.5),
    'MentalArithmetic': dict(dataset='MentalArithmetic', **CB, seeds=[0, 1], select='roc_auc', chance=0.5),
    'STEW-rest': dict(dataset='STEW', protocol='cbramod', task='rest-task', folds=list(range(7)), seeds=[0], select='kappa', chance=0.0),
    'SleepEDF': dict(dataset='SleepEDF', protocol='split', folds=[None], seeds=[0], select='kappa', chance=0.0),
    'SEED': dict(dataset='SEED', protocol='subject', folds=[None], seeds=[0], select='kappa', chance=0.0, sub=4),
}
# Added 2026-12-03: the shared set under subject K-fold / LOSO (fs_cv.py), then a per-dataset search of their own (fs_search.py
# screen --targets, fs_perds.py --targets) on the fixed splits of the dDTF-GL pipelines, as the seven TARGETS had; SEED-V's search runs
# use every 4th training window, as SEED's. The shared and motor-imagery searches and their collect / report code iterate TARGETS
# only; every lookup by target name uses ALL_TARGETS.
EXTRA = {
    'SEED-V': dict(dataset='SEED-V', protocol='subject', folds=[None], seeds=[0], select='kappa', chance=0.0, sub=4),
    'STEW-rating3': dict(dataset='STEW', protocol='cbramod', task='rating3', folds=list(range(7)), seeds=[0], select='kappa',
                         chance=0.0),
}
ALL_TARGETS = {**TARGETS, **EXTRA}
OLD = ('ddtf', 'graph', 'spec', 'spect')
NEW = ('wav', 'wavt', 'wava', 'ratio', 'rtime', 'asym', 'stat', 'statt', 'coh', 'icoh')
NEW2 = ('ent', 'wpli')        # 2026-12-04 blocks of the per-dataset set's extension (fs_improve.py); not in the 14-block search
NEW3 = ('slb', 'mib', 'slp', 'mip')   # 2026-12-08 sleep / motor-imagery bands and physiology (fs_improve2.py); not in any search
CHAIN0 = 'dft=1;axb=0;proj=lnt;depth=3;trees=500;lr=0.1'      # the fixed chain of the feature screen


def available(ds, kind):
    """ds may be a sub-window dataset <dataset>__crop<N> (fs_features.py --crops), which has only the new kinds."""
    if kind in OLD:
        src = 'ddtf' if kind == 'graph' else kind
        return os.path.exists(os.path.join(GL_WORK, 'features', ds, src, 'X.npy'))
    return os.path.exists(os.path.join(FS_WORK, 'features', ds, kind, 'X.npy'))


def canon(feat):
    """Kinds in a fixed order, so the same set always gets the same id."""
    order = OLD + NEW + NEW2 + NEW3
    ks = sorted(set(feat.split('+')), key=order.index)
    return '+'.join(ks)


def cid(feat, chain, norm):
    return hashlib.md5(f'{canon(feat)}|{chain}|{norm}'.encode()).hexdigest()[:10]


def run_dir(target, feat, chain, norm, fold, seed, final=False):
    return os.path.join(RUNS, target, 'final' if final else 'search', f'{cid(feat, chain, norm)}__fold{fold}__s{seed}')


MEM_MARGIN = float(os.environ.get('FS_MEM_MARGIN_GB', 0))       # > 0: launch a run only when its estimate + this margin is free
_LAUNCH = threading.Lock()


def mem_available_gb():
    for line in open('/proc/meminfo'):
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) / 1048576
    return float('inf')


def est_gb(target, feat):
    """Rough peak memory of one run: max(3 x the float32 feature matrix, 0.4 GB per 1,000 features) + 2 GB (fitted to the runs
    of 2026-11-30: SEED 17-34 GB, PhysioNet-MI 4-8 GB)."""
    ds, n, F = ALL_TARGETS[target]['dataset'], 0, 0
    for k in canon(feat).split('+'):
        if not available(ds, k):
            continue
        src = os.path.join(GL_WORK, 'features', ds, 'ddtf' if k == 'graph' else k) if k in OLD else os.path.join(FS_WORK, 'features', ds, k)
        shp = np.load(os.path.join(src, 'X.npy'), mmap_mode='r').shape
        n = shp[0]
        F += 20 * round((shp[1] / 5) ** 0.5) if k == 'graph' else shp[1]       # graph: 4 x 5 x C from the 5 x C x C maps
    return max(3 * n * F * 4 / 1e9, 0.4 * F / 1000) + 2


def run(target, feat, chain, norm, fold, seed, threads, final=False, protocol=None, out=None, sub=None, gen=None, xgb=None,
        trainval=False, crops=0, mirror=False):
    """One run of fs_run.py in its own process. protocol / out: a run on another protocol's folds (fs_cv.py: kfold), written to out;
    sub: train on every sub-th training window (fs_nested.py's search runs on SEED / SEED-V); gen: fs_run.py --gen (fs_gen.py);
    trainval: fs_run.py --trainval (train on the training and validation subjects); crops: fs_run.py --crops."""
    t = ALL_TARGETS[target]
    out = out or run_dir(target, feat, chain, norm, fold, seed, final)
    if os.path.exists(os.path.join(out, 'metrics.json')):
        return out
    if MEM_MARGIN > 0:           # one launch at a time; a large run holds the lock a minute so its memory shows before the next check;
        need = est_gb(target, feat) + MEM_MARGIN          # a run that does not fit waits without blocking smaller ones
        while True:
            _LAUNCH.acquire()
            if mem_available_gb() >= need:
                break
            _LAUNCH.release()
            time.sleep(60)
    os.makedirs(out, exist_ok=True)
    args = [PY, os.path.join(HERE, 'fs_run.py'), '--target', target, '--feat', canon(feat), '--chain', chain, '--norm', norm,
            '--seed', str(seed), '--threads', str(threads), '--out', out]
    if fold is not None:
        args += ['--fold', str(fold)]
    if protocol:
        args += ['--protocol', protocol]
    if not final and not protocol and t.get('sub', 1) > 1:
        args += ['--train-sub', str(t['sub'])]
    elif sub and sub > 1:
        args += ['--train-sub', str(sub)]
    if gen:
        args += ['--gen', gen]
    if xgb:
        args += ['--xgb', json.dumps(xgb, sort_keys=True)]
    if trainval:
        args += ['--trainval']
    if crops:
        args += ['--crops', str(crops)]
    if mirror:
        args += ['--mirror']
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', **{k: str(threads) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')})
    with open(os.path.join(out, 'stdout.txt'), 'w') as f:
        proc = subprocess.Popen(['nice', '-n', '10'] + args, stdout=f, stderr=subprocess.STDOUT, env=env)
        if MEM_MARGIN > 0:
            if need - MEM_MARGIN > 4:
                time.sleep(60)
            _LAUNCH.release()
        rc = proc.wait()
    if rc != 0:
        print(f'FAILED {target} {feat} {chain} {norm} fold {fold} seed {seed}: {out}/stdout.txt', flush=True)
    return out


def jobs_for(target, feat, chain, norm, final=False):
    t = ALL_TARGETS[target]
    seeds = range(5) if final else t['seeds']
    return [(target, feat, chain, norm, f, s, final) for f in t['folds'] for s in seeds]


def val_score(target, feat, chain, norm):
    """The pipeline's checkpoint metric on the validation predictions, pooled over folds, mean over the search seeds."""
    t = ALL_TARGETS[target]
    vals = []
    for s in t['seeds']:
        ys, ps, pr = [], [], []
        for f in t['folds']:
            z = np.load(os.path.join(run_dir(target, feat, chain, norm, f, s), 'test_preds.npz'))
            ys.append(z['y_val'].astype(int)), ps.append(z['pred_val'].astype(int)), pr.append(z['proba_val'].astype(float))
        y, p, q = np.concatenate(ys), np.concatenate(ps), np.concatenate(pr)
        vals.append(roc_auc_score(y, q[:, 1]) if t['select'] == 'roc_auc' else cohen_kappa_score(y, p))
    return float(np.mean(vals))


def val_logloss(target, feat, chain, norm):
    """Log loss of the validation probabilities, pooled over folds, mean over the search seeds: the tie-breaker of the per-dataset
    search, for candidates the checkpoint metric cannot tell apart (Mumtaz2016's validation AUROC is 1.000 for many)."""
    from sklearn.metrics import log_loss
    t = ALL_TARGETS[target]
    vals = []
    for s in t['seeds']:
        ys, pr = [], []
        for f in t['folds']:
            z = np.load(os.path.join(run_dir(target, feat, chain, norm, f, s), 'test_preds.npz'))
            ys.append(z['y_val'].astype(int)), pr.append(z['proba_val'].astype(float))
        y, q = np.concatenate(ys), np.clip(np.concatenate(pr), 1e-7, 1)
        vals.append(log_loss(y, q / q.sum(1, keepdims=True), labels=list(range(q.shape[1]))))
    return float(np.mean(vals))


def chain_str(c):
    """A chain dict (dft, axb, proj, depth, trees, lr) as fs_run.py's --chain string; the default gives CHAIN0 exactly."""
    return (f"dft={c['dft']:g};axb={int(c['axb'])};proj={'+'.join(c['proj'])};depth={c['depth']};trees={c['trees']};"
            f"lr={c['lr']:g}")


def test_scores(target, feat, chain, norm, metric):
    """Per-seed test values of the final runs (the metric pooled over folds for STEW)."""
    from sklearn.metrics import accuracy_score, balanced_accuracy_score
    t = ALL_TARGETS[target]
    out = []
    for s in range(5):
        ys, ps, pr = [], [], []
        for f in t['folds']:
            z = np.load(os.path.join(run_dir(target, feat, chain, norm, f, s, final=True), 'test_preds.npz'))
            ys.append(z['y'].astype(int)), ps.append(z['pred'].astype(int)), pr.append(z['proba'].astype(float))
        y, p, q = np.concatenate(ys), np.concatenate(ps), np.concatenate(pr)
        out.append({'balanced_acc': balanced_accuracy_score, 'accuracy': accuracy_score, 'kappa': cohen_kappa_score}[metric](y, p)
                   if metric != 'roc_auc' else roc_auc_score(y, q[:, 1]))
    return out


def save(name, obj):
    os.makedirs(RESULTS, exist_ok=True)
    json.dump(obj, open(os.path.join(RESULTS, name), 'w'), indent=1)


def load(name, default=None):
    p = os.path.join(RESULTS, name)
    return json.load(open(p)) if os.path.exists(p) else default
