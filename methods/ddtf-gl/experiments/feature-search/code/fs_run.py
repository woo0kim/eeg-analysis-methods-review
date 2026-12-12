"""One run of the feature search: the repository's gl_plus.fit_predict (unchanged) on a mix of feature blocks.

  python fs_run.py --target BCIC-IV-2a --feat spec+wava --chain 'dft=1;axb=0;proj=lnt' --norm none --seed 0 [--fold k] --out DIR

Blocks ddtf, graph, spec, spect are read from the existing caches ($GL_WORK, read only); the new kinds (fs_features.py) from
$FS_WORK. A kind a dataset does not have (fs_features.py skips it, e.g. asym without left / right pairs) is left out of that
dataset's run and recorded. --norm subject z-scores every feature within each subject over all of that subject's windows before the
chain: it uses the unlabelled windows of the validation and test subjects (transductive), so it is reported separately.
--gen (2026-12-04, fs_gen.py): generated features fitted on the run's training samples (ts, csp), Sleep-EDF-78's within-sequence
context (ctx<K>) and forward-backward smoothing of the probabilities (hmm), comma-separated.
--xgb (2026-12-07, fs_xgb.py): a JSON object of XGBoost settings (gl_plus.fit_predict xgb=); 'early_stopping_rounds' stops the boosting
on the run's validation subjects (evals[0]), never its test subjects.
--trainval (2026-12-08, fs_improve2.py): train on the training and the validation subjects; the configuration is fixed and no epoch or
iteration is chosen, so the validation subjects are not needed for selection (their predictions are then in-sample, never used).
--gen stk<K> (2026-12-08, Sleep-EDF-78): a second stage over the 20-epoch sequence (fs_gen.stack): the chain's class probabilities
of the K epochs before and after each epoch, inside its sequence, classified by a second XGBoost fitted on out-of-fold probabilities
of the training subjects.
--mirror (2026-12-10, round 4, BCI-IV-2a): adds the left-right mirrored training windows ($FS_WORK/features/<dataset>__mirror,
fs_features.py --mirror) with the left- and right-hand labels swapped (same subject, so out-of-fold projections keep both copies of a
subject together); validation and test windows are never mirrored.
--crops N (2026-12-08, as ATCNet's sliding windows): the blocks of N overlapping sub-windows of each window ($FS_WORK/features/
<dataset>__crop<N>, fs_features.py --crops): every sub-window of a training window is a training sample (same label and subject), and
a window's prediction is the mean of its N sub-windows' probabilities.
Writes DIR/metrics.json and DIR/test_preds.npz in run_gl_plus.py's schema.
"""
import argparse
import json
import os
import socket
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fs_common import ALL_TARGETS as TARGETS, BASE, FS_WORK, GL_WORK, available  # noqa: E402   (TARGETS + EXTRA)

sys.path.insert(0, BASE)
import gl_plus  # noqa: E402
import protocols  # noqa: E402
from run_gl import scores  # noqa: E402

OLD = ('ddtf', 'graph', 'spec', 'spect')


def load_blocks(ds, feat):
    blocks, ranges, n0 = [], {}, 0
    for k in feat:
        if k in OLD:
            X, _ = gl_plus.load(GL_WORK, ds, (k,))
        else:
            X = np.asarray(np.load(os.path.join(FS_WORK, 'features', ds, k, 'X.npy'), mmap_mode='r'), np.float32)
        blocks.append(X)
        ranges[k] = (n0, n0 + X.shape[1])
        n0 += X.shape[1]
    return (blocks[0] if len(blocks) == 1 else np.concatenate(blocks, 1)), ranges


def per_subject(X, groups):
    X = np.array(X, np.float32, copy=True)
    for g in np.unique(groups):
        m = groups == g
        mu, sd = X[m].mean(0), X[m].std(0)
        X[m] = (X[m] - mu) / (sd + 1e-6)
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', required=True, choices=list(TARGETS))
    ap.add_argument('--feat', required=True)
    ap.add_argument('--chain', default='')
    ap.add_argument('--norm', default='none', choices=['none', 'subject'])
    ap.add_argument('--fold', type=int, default=None)
    ap.add_argument('--protocol', default=None, help='override the target\'s protocol, e.g. kfold / loso (tools/folds)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--train-sub', type=int, default=1)
    ap.add_argument('--gen', default='', help='fs_gen.py: ts, csp, ctx<K>, hmm (comma-separated)')
    ap.add_argument('--xgb', default='', help='JSON object of XGBoost settings (fs_xgb.py)')
    ap.add_argument('--mirror', action='store_true', help='add the mirrored training windows, hand labels swapped (BCI-IV-2a)')
    ap.add_argument('--crops', type=int, default=0, help='N sub-windows per window (fs_features.py --crops)')
    ap.add_argument('--trainval', action='store_true', help='train on the training and validation subjects (fixed configuration)')
    ap.add_argument('--threads', type=int, default=int(os.environ.get('GL_THREADS', 3)))
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    t = TARGETS[a.target]
    ds = t['dataset']
    want = [k for k in a.feat.split('+') if k]
    fds = f'{ds}__crop{a.crops}' if a.crops else ds
    assert not (a.crops and (set(want) & set(OLD) or a.gen)), '--crops: new kinds only, no --gen'
    feat = [k for k in want if available(fds, k)]
    assert feat, (ds, want, 'no available block')
    c = gl_plus.parse(a.chain)
    c['feat'] = tuple(feat)
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, 'log.txt'), 'w')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    fdir = os.path.join(GL_WORK, 'features', ds, 'ddtf')
    meta = dict(np.load(os.path.join(fdir, 'meta.npz')))
    if os.path.exists(os.path.join(fdir, 'split_keys.json')):
        meta['_split_keys'] = json.load(open(os.path.join(fdir, 'split_keys.json')))
    X, ranges = load_blocks(fds, feat)
    proto = a.protocol or t['protocol']
    sp = protocols.splits(ds, meta, proto, t.get('task'), a.fold, a.seed)
    if a.train_sub > 1:
        sp['train'] = sp['train'][::a.train_sub]
    if a.trainval:
        assert not a.xgb, '--trainval leaves no validation subjects for early stopping'
        sp['train'] = np.sort(np.concatenate([sp['train'], sp['val']]))
    y = sp['y']
    groups = gl_plus.subjects(ds, meta)
    if a.mirror:
        assert ds == 'BCIC-IV-2a' and not a.crops, 'mirror: BCI-IV-2a (0 left hand <-> 1 right hand), without --crops'
        Xm, _ = load_blocks(f'{ds}__mirror', feat)
        n0 = len(y)
        X = np.concatenate([np.asarray(X, np.float32), np.asarray(Xm, np.float32)])
        y = np.concatenate([y, np.array([1, 0, 2, 3])[y]])
        groups = np.concatenate([groups, groups])
        sp = dict(sp, train=np.concatenate([sp['train'], sp['train'] + n0]), y=y)
    sp['groups'] = groups
    if a.norm == 'subject':
        X = per_subject(X, groups)
    gens = [g for g in a.gen.split(',') if g]
    gen_info = {}
    if gens:
        import fs_gen
        X, gen_info = fs_gen.add(X, gens, ds, meta, sp, FS_WORK, log)
    log(f'{a.target} fold={a.fold} seed={a.seed} feat={"+".join(feat)} (asked {"+".join(want)}) chain={gl_plus.name(c)} '
        f'norm={a.norm}; X {X.shape}; train {len(sp["train"])}, val {len(sp["val"])}, test {len(sp["test"])}')
    if a.crops:                  # sub-window rows: window i -> rows i * N ... i * N + N - 1
        N = a.crops
        assert X.shape[0] == len(y) * N, (X.shape, len(y), N)
        rows = lambda idx: (np.asarray(idx)[:, None] * N + np.arange(N)).ravel()     # noqa: E731
        fy, fg, ftr, fev = np.repeat(y, N), np.repeat(groups, N), rows(sp['train']), [rows(sp['val']), rows(sp['test'])]
    else:
        fy, fg, ftr, fev = y, groups, sp['train'], [sp['val'], sp['test']]
    cache = None if c['dft'] >= 1 or gens or a.crops or a.mirror else os.path.join(FS_WORK, 'cache', ds, '+'.join(feat) + ('__subj' if a.norm == 'subject' else ''))
    xgb = json.loads(a.xgb) if a.xgb else None
    (pv, pt), rec = gl_plus.fit_predict(X, fy, ftr, fev, a.seed, c, fg, threads=a.threads,
                                        cache=cache, log=log, xgb=xgb, es_eval=0 if xgb and xgb.get('early_stopping_rounds') else None)
    if a.crops:
        pv, pt = (q.reshape(-1, a.crops, q.shape[1]).mean(1) for q in (pv, pt))
        log(f'crops: mean of {a.crops} sub-window predictions per window')
    stk = [g for g in gens if g.startswith('stk')]
    if stk:
        (pv, pt), rec['stack'] = fs_gen.stack(X, y, sp, groups, meta, a.seed, c, int(stk[0][3:]), (pv, pt), threads=a.threads,
                                              log=log, save=os.path.join(a.out, 'stage1_proba.npz'))
    if 'hmm' in gens:
        pv = fs_gen.hmm(pv, sp['val'], sp['train'], y, meta) if len(sp['val']) else pv
        pt = fs_gen.hmm(pt, sp['test'], sp['train'], y, meta) if len(sp['test']) else pt
        log('hmm: probabilities smoothed over each 20-epoch sequence')
    res = dict(target=a.target, dataset=ds, protocol=proto, fold=a.fold, seed=a.seed, feat='+'.join(feat), feat_asked='+'.join(want), norm=a.norm,
               chain=a.chain, gen=a.gen, gen_features=gen_info, trainval=a.trainval, crops=a.crops, mirror=a.mirror, host=socket.gethostname(), threads=a.threads, train_sub=a.train_sub,
               blocks={k: list(v) for k, v in ranges.items()}, val=scores(y[sp['val']], pv), test=scores(y[sp['test']], pt), **rec)
    res['seconds']['run'] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(a.out, 'metrics.json'), 'w'), indent=1)
    np.savez_compressed(os.path.join(a.out, 'test_preds.npz'), y=y[sp['test']].astype(np.int8), pred=pt.argmax(1).astype(np.int8),
                        proba=pt.astype(np.float16), y_val=y[sp['val']].astype(np.int8), pred_val=pv.argmax(1).astype(np.int8),
                        proba_val=pv.astype(np.float16))
    log('test ' + ' '.join(f'{k} {v:.4f}' for k, v in res['test'].items() if k != 'cm'))
    log('val  ' + ' '.join(f'{k} {v:.4f}' for k, v in res['val'].items() if k != 'cm'))
    log(f'done in {res["seconds"]["run"]:.0f} s')


if __name__ == '__main__':
    main()
