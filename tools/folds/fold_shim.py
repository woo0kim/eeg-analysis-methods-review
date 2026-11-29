"""Run any LMDB pipeline of this repository on a pinned LOSO / K-fold split without editing its code.

Installed at interpreter start by tools/folds/site/sitecustomize.py when FOLD_DATASET is set (put tools/folds/site on PYTHONPATH):

  FOLD_DATASET   dataset name of tools/folds/<name>.json (BCIC-IV-2a, PhysioNet-MI, Mumtaz2016, MentalArithmetic, SEED, SEED-V)
  FOLD_PROTOCOL  loso | kfold
  FOLD_INDEX     fold number (LOSO: the index of the test subject in the file's subject list)
  FOLD_OUT       directory for fold.json (the fold's subjects and sample counts) and eval_test.npz (below); optional

What it changes, and nothing else:
  1. lmdb.open() returns the same environment, except that reading '__keys__' gives the fold's train / val / test key lists instead of
     the fixed split's. Every CBraMod-format loader (CBraMod's datasets/*.py, our run_eegnet / run_dgcnn / run_models / run_emo, LaBraM's
     run_labram.py) reads its split from that one entry, so the samples, preprocessing and everything downstream stay the same. The
     keys are pooled in the LMDB's order (train, val, test) and assigned by subject (tools/folds/subjects.py); every key must belong to
     a subject of the fold file and every subject of the fold must have keys.
  2. sklearn.metrics.roc_auc_score returns NaN instead of raising when the labels hold one class (a LOSO test subject of Mumtaz2016 has
     one class; CBraMod's Evaluator would crash after training). The returned score of every other call is unchanged.
  3. The last call of balanced_accuracy_score and of roc_auc_score in the process (y_true with hard predictions, and with scores) is
     saved to FOLD_OUT/eval_test.npz at exit. In CBraMod's Trainer the test set is scored last, once, at the epoch chosen on validation;
     the arrays are kept only if their length equals the fold's test sample count. Metrics over all folds are computed from these
     (tools/folds/collect.py), as a per-subject metric is undefined for one-class subjects.
"""
import atexit
import json
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from subjects import subject_of  # noqa: E402
sys.path.remove(HERE)

DS, PROTO, IDX = os.environ['FOLD_DATASET'], os.environ['FOLD_PROTOCOL'], int(os.environ['FOLD_INDEX'])
OUT = os.environ.get('FOLD_OUT')
FOLD = json.load(open(os.path.join(HERE, f'{DS}.json')))[PROTO][IDX]
PART = {str(s): p for p in ('train', 'val', 'test') for s in FOLD[p]}
STATE = {'n_test': None, 'bal': None, 'auc': None}


def fold_keys(orig):
    out = {'train': [], 'val': [], 'test': []}
    seen = set()
    for part in ('train', 'val', 'test'):
        for k in orig[part]:
            s = subject_of(DS, k)
            if s not in PART:
                raise KeyError(f'[fold-shim] key {k!r}: subject {s!r} is not in {DS}.json')
            out[PART[s]].append(k)
            seen.add(s)
    missing = set(PART) - seen
    assert not missing, f'[fold-shim] no samples for subjects {sorted(missing)}'
    STATE['n_test'] = len(out['test'])
    info = {'dataset': DS, 'protocol': PROTO, 'fold': IDX, **{f'{p}_subjects': FOLD[p] for p in out},
            **{f'n_{p}': len(out[p]) for p in out}}
    print(f'[fold-shim] {DS} {PROTO} fold {IDX}: subjects {len(FOLD["train"])} / {len(FOLD["val"])} / {len(FOLD["test"])}, '
          f'samples {len(out["train"])} / {len(out["val"])} / {len(out["test"])}', file=sys.stderr, flush=True)
    if OUT:
        os.makedirs(OUT, exist_ok=True)
        json.dump(info, open(os.path.join(OUT, 'fold.json'), 'w'), indent=1)
    return out


def install_lmdb():
    try:
        import lmdb
    except ImportError:
        return
    _open = lmdb.open
    cache = {}

    class Txn:
        def __init__(self, t, path):
            self._t, self._path = t, path

        def get(self, key, *a, **kw):
            if key == b'__keys__':
                if self._path not in cache:
                    cache[self._path] = pickle.dumps(fold_keys(pickle.loads(self._t.get(key, *a, **kw))))
                return cache[self._path]
            return self._t.get(key, *a, **kw)

        def __enter__(self):
            self._t.__enter__()
            return self

        def __exit__(self, *a):
            return self._t.__exit__(*a)

        def __getattr__(self, name):
            return getattr(self._t, name)

    class Env:
        def __init__(self, e, path):
            self._e, self._path = e, path

        def begin(self, *a, **kw):
            return Txn(self._e.begin(*a, **kw), self._path)

        def __getattr__(self, name):
            return getattr(self._e, name)

    def open_(path, *a, **kw):
        return Env(_open(path, *a, **kw), os.path.realpath(path))

    lmdb.open = open_


def install_metrics():
    import numpy as np
    import sklearn.metrics as M
    _bal, _auc = M.balanced_accuracy_score, M.roc_auc_score

    def balanced_accuracy_score(y_true, y_pred, *a, **kw):
        STATE['bal'] = (np.asarray(y_true).copy(), np.asarray(y_pred).copy())
        return _bal(y_true, y_pred, *a, **kw)

    def roc_auc_score(y_true, y_score, *a, **kw):
        STATE['auc'] = (np.asarray(y_true).copy(), np.asarray(y_score).copy())
        if len(np.unique(np.asarray(y_true))) < 2:
            return float('nan')
        return _auc(y_true, y_score, *a, **kw)

    # `from sklearn.metrics import X` (CBraMod's Evaluator) and `sklearn.metrics.X(...)` (pyhealth, LaBraM) both read these names
    M.balanced_accuracy_score, M.roc_auc_score = balanced_accuracy_score, roc_auc_score

    @atexit.register
    def dump():
        if not OUT or STATE['n_test'] is None:
            return
        arrays = {}
        for name, v in (('pred', STATE['bal']), ('score', STATE['auc'])):
            if v is not None and len(v[0]) == STATE['n_test']:
                arrays['y'], arrays[name] = v[0].reshape(-1).astype(np.int16), np.squeeze(v[1])
        if arrays:
            np.savez_compressed(os.path.join(OUT, 'eval_test.npz'), **arrays)


install_lmdb()
install_metrics()
