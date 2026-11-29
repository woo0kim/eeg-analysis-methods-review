"""Scores of every LOSO / K-fold run (tools/folds) -> <out>/runs.json (one record per run) and <out>/results.json (per dataset,
protocol and model), plus a compact copy of each run for the repository (<out>/runs/<run>/: record.json and test.npz).

Run names: <dataset>__<loso|kfold>__fold<NNN>__<model>__s<seed>; the runs exported to the repository (export_runs.py: record.json, test.npz
in methods/<method>/experiments/subject-cv/logs/runs) are read as well, so every number recomputes from the repository., from tools/folds/add_jobs.py (networks) and methods/ddtf-gl/code/jobs.py
subject-cv (dDTF-GL as `ddtf-gl`, dDTF-GL+ as `ddtf-gl-plus`). Test predictions of a run, by pipeline:
  eval_test.npz   CBraMod's Trainer (CBraMod's four datasets): labels, predictions and, for binary tasks, scores, recorded by fold_shim.py
                  at the one test evaluation, after the epoch chosen on validation
  test_preds.npz  the SEED / Sleep-EDF / STEW trainers and dDTF-GL (selected epoch; dDTF-GL also class probabilities)
  preds.npz       LaBraM (every epoch's validation and test probabilities): the epoch is chosen as CBraMod's monitor does, the first with
                  the best validation kappa (multi-class) or AUROC (binary)
Metrics: balanced accuracy, kappa, weighted F1, accuracy, macro F1, and AUROC for binary tasks with scores. Per fold, and pooled over the
folds of a seed: every sample is predicted once by a model that never saw its subject, so the pooled metric is defined even where a
fold's is not (a LOSO test subject of Mumtaz2016 has one class). Reported per (dataset, protocol, model): the pooled metric, mean ± SD
over seeds (LOSO: one seed), and the mean ± SD over folds. LOSO also gives each subject's accuracy (for paired tests between models).

usage: python tools/folds/collect.py --out DIR RUNS_DIR [RUNS_DIR ...]
"""
import argparse
import glob
import json
import os
import re
import warnings
import zipfile

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score, roc_auc_score)

HERE = os.path.dirname(os.path.abspath(__file__))
warnings.filterwarnings("ignore", category=UserWarning)
NAME = re.compile(r'^(?P<ds>[^_]+)__(?P<proto>loso|kfold)__fold(?P<fold>\d+)__(?P<model>[^_]+)__s(?P<seed>\d+)$')
EPOCHS = 50
CLASSES = {'BCIC-IV-2a': 4, 'PhysioNet-MI': 4, 'Mumtaz2016': 2, 'MentalArithmetic': 2, 'SEED': 3, 'SEED-V': 5, 'SleepEDF': 5,
           'STEW-rest': 2, 'STEW-rating3': 3}


def fold_counts(ds, proto):
    f = json.load(open(os.path.join(HERE, f'{"STEW" if ds.startswith("STEW") else ds}.json')))[proto]
    if ds.startswith('STEW'):
        f = f['rest-task' if ds == 'STEW-rest' else 'rating3']
    return f


def labram(d):
    """LaBraM's preds.npz -> (y, pred, score, best epoch); None while the run is incomplete."""
    try:
        z = np.load(os.path.join(d, 'preds.npz'))
        pv, pt, yv, yt = z['val'], z['test'], z['y_val'].astype(int), z['y_test'].astype(int)
    except (zipfile.BadZipFile, EOFError, KeyError, OSError, ValueError):
        return None
    n = min(len(pv), len(pt))
    if n < EPOCHS:
        return None
    if pv.shape[-1] == 1:                                         # binary: sigmoid probabilities, monitor = validation AUROC
        sv = [roc_auc_score(yv, pv[e].reshape(-1)) for e in range(n)]
        e = int(np.argmax(sv))
        s = pt[e].reshape(-1)
        return yt, (s > 0.5).astype(int), s, e + 1
    kv = [cohen_kappa_score(yv, pv[e].argmax(-1)) for e in range(n)]
    e = int(np.argmax(kv))
    return yt, pt[e].argmax(-1), None, e + 1


def load(d, model):
    """(y, pred, score or None, best epoch or None) of a finished run, else None."""
    if os.path.exists(os.path.join(d, 'test.npz')) and os.path.exists(os.path.join(d, 'record.json')):   # exported (export_runs.py)
        z, rec = np.load(os.path.join(d, 'test.npz')), json.load(open(os.path.join(d, 'record.json')))
        return z['y'].astype(int), z['pred'].astype(int), (z['score'].astype(float) if 'score' in z.files else None), rec.get('best_epoch')
    if os.path.exists(os.path.join(d, 'eval_test.npz')):
        z = np.load(os.path.join(d, 'eval_test.npz'))
        return z['y'].astype(int), z['pred'].astype(int), (z['score'].astype(float) if 'score' in z.files else None), None
    if os.path.exists(os.path.join(d, 'preds.npz')):
        return labram(d)
    if os.path.exists(os.path.join(d, 'test_preds.npz')):
        z = np.load(os.path.join(d, 'test_preds.npz'))
        if model == 'lseqsleepnet':                                  # written by l-seqsleepnet/experiments/subject-cv/code/export.py
            return z['y'].astype(int), z['pred'].astype(int), None, None
        if model.startswith('ddtf'):
            if not os.path.exists(os.path.join(d, 'metrics.json')):
                return None
            p = z['proba'].astype(float)
            return z['y'].astype(int), z['pred'].astype(int), (p[:, 1] if p.shape[1] == 2 else None), None
        m = os.path.join(d, 'metrics.json')
        if not os.path.exists(m) or len(json.load(open(m))) < EPOCHS:
            return None
        return (z['y'].astype(int).reshape(-1), z['pred'].astype(int).reshape(-1), None,
                int(z['best_epoch']) if 'best_epoch' in z.files else None)
    return None


def metrics(y, p, s=None, k=None):
    r = {'balanced_acc': balanced_accuracy_score(y, p), 'kappa': cohen_kappa_score(y, p) if len(set(y) | set(p)) > 1 else float('nan'),
         'weighted_f1': f1_score(y, p, average='weighted'), 'accuracy': accuracy_score(y, p),
         'macro_f1': f1_score(y, p, average='macro', labels=list(range(k)) if k else None)}
    if s is not None and len(set(y)) == 2:
        r['roc_auc'] = roc_auc_score(y, s)
    return {a: float(b) for a, b in r.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('runs', nargs='+')
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, 'runs'), exist_ok=True)
    recs, preds = [], {}
    for root in a.runs:
        for d in sorted(glob.glob(os.path.join(root, '*__*__fold*__*__s*'))):
            m = NAME.match(os.path.basename(d))
            if not m or not os.path.isdir(d):
                continue
            ds, proto, fold, model, seed = m['ds'], m['proto'], int(m['fold']), m['model'], int(m['seed'])
            got = load(d, model)
            if got is None:
                continue
            y, p, s, best = got
            fold_def = fold_counts(ds, proto)[fold]
            r = dict(run=os.path.basename(d), dataset=ds, protocol=proto, fold=fold, model=model, seed=seed, n_test=int(len(y)),
                     test_subjects=fold_def['test'], best_epoch=best, metrics=metrics(y, p, s, CLASSES[ds]))
            host = os.path.join(d, 'host.txt')
            if os.path.exists(host):
                r['host'] = open(host).read().split()[0]
            recs.append(r)
            preds[(ds, proto, model, seed, fold)] = (y, p, s)
            out = os.path.join(a.out, 'runs', r['run'])
            os.makedirs(out, exist_ok=True)
            json.dump(r, open(os.path.join(out, 'record.json'), 'w'), indent=1)
            np.savez_compressed(os.path.join(out, 'test.npz'), y=y.astype(np.int8), pred=p.astype(np.int8),
                                **({'score': s.astype(np.float16)} if s is not None else {}))
    json.dump(recs, open(os.path.join(a.out, 'runs.json'), 'w'))
    results = []
    for key in sorted({(r['dataset'], r['protocol'], r['model']) for r in recs}):
        ds, proto, model = key
        nf = len(fold_counts(ds, proto))
        seeds = sorted({r['seed'] for r in recs if (r['dataset'], r['protocol'], r['model']) == key})
        row = dict(dataset=ds, protocol=proto, model=model, n_folds=nf, seeds_complete=[], seeds_incomplete={})
        pooled, per_fold, subj = [], [], {}
        for sd in seeds:
            got = [preds.get((ds, proto, model, sd, f)) for f in range(nf)]
            done = [f for f in range(nf) if got[f] is not None]
            per_fold += [metrics(*got[f], CLASSES[ds]) for f in done]
            if len(done) < nf:
                row['seeds_incomplete'][sd] = len(done)
                continue
            row['seeds_complete'].append(sd)
            y = np.concatenate([g[0] for g in got])
            p = np.concatenate([g[1] for g in got])
            s = np.concatenate([g[2] for g in got]) if all(g[2] is not None for g in got) else None
            pooled.append(metrics(y, p, s, CLASSES[ds]))
            if proto == 'loso':
                for f in range(nf):
                    subj.setdefault(str(fold_counts(ds, proto)[f]['test'][0]), []).append(float((got[f][0] == got[f][1]).mean()))
        names = sorted({k for m in per_fold for k in m})
        if pooled:
            row['pooled'] = {k: [float(np.mean([m[k] for m in pooled if k in m])), float(np.std([m[k] for m in pooled if k in m], ddof=1))
                                 if len(pooled) > 1 else None] for k in names if any(k in m for m in pooled)}
            row['pooled_per_seed'] = pooled
        row['per_fold'] = {k: [float(np.nanmean([m.get(k, np.nan) for m in per_fold])), float(np.nanstd([m.get(k, np.nan) for m in per_fold], ddof=1))
                               if len(per_fold) > 1 else None] for k in names}
        row['n_runs'] = len(per_fold)
        if subj:
            row['subject_accuracy'] = {k: float(np.mean(v)) for k, v in subj.items()}
        results.append(row)
    json.dump(results, open(os.path.join(a.out, 'results.json'), 'w'), indent=1)
    for row in results:
        head = 'balanced_acc' if not row['dataset'].startswith(('SleepEDF', 'STEW')) else ('kappa' if row['dataset'] == 'SleepEDF' else 'accuracy')
        pm = row.get('pooled', {}).get(head)
        pf = row['per_fold'].get(head)
        print(f"{row['dataset']:16s} {row['protocol']:5s} {row['model']:16s} runs {row['n_runs']:4d}/{row['n_folds'] * max(1, len(row['seeds_complete']) + len(row['seeds_incomplete']))} "
              f"seeds {row['seeds_complete']}{' incomplete ' + str(row['seeds_incomplete']) if row['seeds_incomplete'] else ''} | {head} pooled "
              + (f"{pm[0]:.4f}" + (f" ± {pm[1]:.4f}" if pm[1] is not None else '') if pm else '   -  ')
              + (f" | per fold {pf[0]:.4f} ± {pf[1]:.4f}" if pf and pf[1] is not None else ''))


if __name__ == '__main__':
    main()
