"""Generated features and post-processing for fs_run.py --gen (added 2026-12-04, for the per-dataset set's extension, fs_improve.py).
Everything fitted here is fitted on the run's training samples only and then applied to every sample; no label of a validation or test
sample is read.

  ts      tangent-space features of the fbcov block (fs_features.py): per band, each window's covariance (plus a ridge of 1e-3 of its
          mean eigenvalue) is whitened by the log-Euclidean mean of the training windows' covariances and mapped by the matrix
          logarithm; upper triangle, off-diagonal entries x sqrt(2)                       -> 9 * C (C + 1) / 2
  csp     filter-bank CSP: per band, filters from the training windows' class-mean trace-normalised covariances (two classes: the 3
          filters at each end of the generalised eigenvalues; more classes: each class against the mean of the others, 2 at each
          end); a window's feature is the log of each filter's share of the band's filtered variance  -> 9 * 6 or 9 * 4 * classes
  ctx<K>  Sleep-EDF-78 only: the run's blocks of the K epochs before and after each epoch, inside the epoch's own 20-epoch sequence
          (the sequences the sleep networks are trained and tested on; at a sequence edge the nearest epoch inside it is repeated);
          no labels are used                                                               -> (2K + 1) x the blocks
  tcsp    (2026-12-08, BCI-IV-2a; EEGNet / EEG Conformer learn spatial filters per frequency band and pool power over short steps)
          csp's filters (fitted on the run's training windows) applied to the fbcovt block: each band's 1-s windows stepped by 0.5 s,
          the log of each filter's share of the window's filtered variance                 -> 9 * W * (6 or 4 * classes)
  xdn     (2026-12-10, round 4, BCI-IV-2a; EEGNet / EEG Conformer apply learned spatial filters to the time-locked signal) xDAWN on
          the erp block (0.5-12 Hz, 25 Hz): per class, the 2 generalised eigenvectors of the class-average response's covariance
          against the training windows' covariance (both from the run's training windows); each window's filtered time courses, and
          its correlation with each class's filtered template, overall and per filter; a training window's templates leave out its
          own subject (cross-fitted), so its correlations are not in-sample               -> 8 * T + 4 + 32 (4 classes)
  stk<K>  Sleep-EDF-78 only (2026-12-08), a second stage after the chain: the chain is refitted on 4 subject groups of the training
          samples (GroupKFold) to give out-of-fold class probabilities for every training epoch; a second XGBoost (depth 4, 300
          trees, learning rate 0.05, subsample and colsample 0.8) is fitted on the probabilities of each epoch and of the K epochs
          before and after it inside its 20-epoch sequence (edges repeated, as ctx), and applied to the full chain's probabilities
          of the validation and test epochs; neighbours are always the same recording, so the same subject and the same group
  hmm     Sleep-EDF-78 only, after the classifier: its probabilities are smoothed by forward-backward over each 20-epoch sequence,
          with stage transitions and stage frequencies counted on the training sequences; adds no features
"""
import json
import os

import numpy as np

SEQ = 20


def _sym(rows, C):
    iu = np.triu_indices(C)
    M = np.zeros(rows.shape[:-1] + (C, C), np.float64)
    M[..., iu[0], iu[1]] = rows
    M[..., iu[1], iu[0]] = rows
    return M


def _fn(M, f):
    w, V = np.linalg.eigh(M)
    return (V * f(w)[..., None, :]) @ np.swapaxes(V, -1, -2)


def _ridge(M):
    C = M.shape[-1]
    return M + (1e-3 * np.trace(M, axis1=-2, axis2=-1) / C)[..., None, None] * np.eye(C)


def load_fbcov(fs_work, ds):
    d = os.path.join(fs_work, 'features', ds, 'fbcov')
    info = json.load(open(os.path.join(d, 'info.json')))
    return np.load(os.path.join(d, 'X.npy'), mmap_mode='r'), int(info['n_channels']), len(info['fbands'])


def _band(Xc, rows, b, C):
    P = C * (C + 1) // 2
    return _ridge(_sym(np.asarray(Xc[rows, b * P:(b + 1) * P], np.float64), C))


def tangent(Xc, C, nb, tr, chunk=1024):
    n, P = Xc.shape[0], C * (C + 1) // 2
    iu = np.triu_indices(C)
    wgt = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    tr = np.sort(tr)
    out = np.zeros((n, nb * P), np.float32)
    for b in range(nb):
        acc = np.zeros((C, C))
        for s in range(0, len(tr), chunk):
            acc += _fn(_band(Xc, tr[s:s + chunk], b, C), np.log).sum(0)
        W = _fn(acc / len(tr), lambda w: np.exp(-0.5 * w))               # (log-Euclidean mean)^(-1/2)
        for s in range(0, n, chunk):
            T = _fn(W @ _band(Xc, np.arange(s, min(s + chunk, n)), b, C) @ W, np.log)
            out[s:s + chunk, b * P:(b + 1) * P] = (T[:, iu[0], iu[1]] * wgt).astype(np.float32)
    return out


def load_fbcovt(fs_work, ds):
    d = os.path.join(fs_work, 'features', ds, 'fbcovt')
    info = json.load(open(os.path.join(d, 'info.json')))
    return np.load(os.path.join(d, 'X.npy'), mmap_mode='r'), int(info['n_steps'])


def csp_filters(Xc, C, nb, tr, y, chunk=2048):
    """csp's filters for every band (a list of (C, F) arrays), from the training windows tr."""
    from scipy.linalg import eigh
    tr = np.sort(tr)
    classes = np.unique(y[tr])
    out = []
    for b in range(nb):
        S = {c: np.zeros((C, C)) for c in classes}
        cnt = {c: 0 for c in classes}
        for s in range(0, len(tr), chunk):
            idx = tr[s:s + chunk]
            M = _band(Xc, idx, b, C)
            M /= np.trace(M, axis1=-2, axis2=-1)[:, None, None]
            for c in classes:
                k = y[idx] == c
                S[c] += M[k].sum(0)
                cnt[c] += int(k.sum())
        S = {c: S[c] / max(cnt[c], 1) for c in classes}
        if len(classes) == 2:
            _, V = eigh(S[classes[0]], S[classes[0]] + S[classes[1]])
            F = V[:, [0, 1, 2, C - 3, C - 2, C - 1]]
        else:
            F = []
            for c in classes:
                rest = np.mean([S[d] for d in classes if d != c], 0)
                _, V = eigh(S[c], S[c] + rest)
                F.append(V[:, [0, 1, C - 2, C - 1]])
            F = np.concatenate(F, 1)
        out.append(F)
    return out


def tcsp(Xt, C, nb, W, filters, chunk=1024):
    """The filters applied to the 1-s band covariances of fbcovt (n, nb * W * P): log share of each filter's variance per step."""
    n, P = Xt.shape[0], C * (C + 1) // 2
    feats = []
    for b in range(nb):
        F = filters[b]
        for w in range(W):
            f = np.zeros((n, F.shape[1]), np.float32)
            c0 = (b * W + w) * P
            for s in range(0, n, chunk):
                M = _ridge(_sym(np.asarray(Xt[s:s + chunk, c0:c0 + P], np.float64), C))
                v = np.maximum(np.einsum('cj,ncd,dj->nj', F, M, F), 1e-30)
                f[s:s + chunk] = np.log(v / v.sum(1, keepdims=True)).astype(np.float32)
            feats.append(f)
    return np.concatenate(feats, 1)


def load_erp(fs_work, ds):
    d = os.path.join(fs_work, 'features', ds, 'erp')
    info = json.load(open(os.path.join(d, 'info.json')))
    return np.load(os.path.join(d, 'X.npy'), mmap_mode='r'), int(info['n_channels']), int(info['n_times'])


def xdawn(E, C, T, tr, y, groups, nf=2):
    """xDAWN features (see the module docstring) for every window of E (n, C * T)."""
    from scipy.linalg import eigh
    tr = np.sort(tr)
    classes = np.unique(y[tr])
    X = np.asarray(E, np.float64).reshape(-1, C, T)
    Xt = X[tr]
    Cx = np.einsum('nct,ndt->cd', Xt, Xt) / (len(tr) * T)
    Cx += 1e-3 * np.trace(Cx) / C * np.eye(C)
    F = []
    for k in classes:
        P = Xt[y[tr] == k].mean(0)
        _, V = eigh(P @ P.T / T, Cx)
        F.append(V[:, -nf:])
    F = np.concatenate(F, 1)                                             # (C, nf * K)
    S = np.einsum('cf,nct->nft', F, X)                                   # filtered time courses (n, nf * K, T)

    def corr(a, b):                                                      # correlation of (n, f, T) with (f, T), overall and per filter
        a = a - a.mean(-1, keepdims=True)
        b = b - b.mean(-1, keepdims=True)
        per = (a * b).sum(-1) / np.maximum(np.sqrt((a ** 2).sum(-1) * (b ** 2).sum(-1)), 1e-12)
        tot = (a * b).sum((-1, -2)) / np.maximum(np.sqrt((a ** 2).sum((-1, -2)) * (b ** 2).sum((-1, -2))), 1e-12)
        return tot, per
    ytr, gtr = y[tr], np.asarray(groups)[tr]
    proto = {k: S[tr][ytr == k].mean(0) for k in classes}                # all training windows: for every non-training window
    tot = np.zeros((len(X), len(classes)))
    per = np.zeros((len(X), len(classes), F.shape[1]))
    for j, k in enumerate(classes):
        tot[:, j], per[:, j] = corr(S, proto[k])
    for g in np.unique(gtr):                                             # training windows: templates without their own subject
        rows = tr[gtr == g]
        for j, k in enumerate(classes):
            m = (ytr == k) & (gtr != g)
            tot[rows, j], per[rows, j] = corr(S[rows], S[tr][m].mean(0))
    return np.concatenate([S.reshape(len(X), -1), tot, per.reshape(len(X), -1)], 1).astype(np.float32)


def csp(Xc, C, nb, tr, y, chunk=2048):
    n = Xc.shape[0]
    feats = []
    for b, F in enumerate(csp_filters(Xc, C, nb, tr, y, chunk)):
        f = np.zeros((n, F.shape[1]), np.float32)
        for s in range(0, n, chunk):
            v = np.einsum('cj,ncd,dj->nj', F, _band(Xc, np.arange(s, min(s + chunk, n)), b, C), F)
            v = np.maximum(v, 1e-30)
            f[s:s + chunk] = np.log(v / v.sum(1, keepdims=True)).astype(np.float32)
        feats.append(f)
    return np.concatenate(feats, 1)


def sequences(meta):
    """Sleep-EDF-78: (first index of each epoch's 20-epoch sequence, position in it); recordings are contiguous, in time order."""
    rec = np.asarray(meta['rec'])
    start = np.r_[0, np.flatnonzero(rec[1:] != rec[:-1]) + 1]
    first = np.repeat(start, np.diff(np.r_[start, len(rec)]))
    pos = np.arange(len(rec)) - first
    assert np.all(np.diff(np.r_[start, len(rec)]) % SEQ == 0), 'a recording is not whole 20-epoch sequences'
    return first + (pos // SEQ) * SEQ, pos % SEQ


def context(X, meta, K):
    s0, p = sequences(meta)
    parts = [X]
    for o in [o for o in range(-K, K + 1) if o]:
        parts.append(X[s0 + np.clip(p + o, 0, SEQ - 1)])
    return np.concatenate(parts, 1)


def stack(X, y, sp, groups, meta, seed, c, K, first, threads=4, log=print, n_groups=4, save=None):
    """Second stage over the sequence (stk<K>); first = the full chain's (proba_val, proba_test) on sp's training samples;
    returns ((proba_val, proba_test), record). save: a path for the first-stage probabilities (out-of-fold on the training samples,
    the full chain's elsewhere), so other second stages can be fitted later without refitting the chain."""
    import time
    import gl_plus
    from sklearn.model_selection import GroupKFold
    from xgboost import XGBClassifier
    t0 = time.time()
    tr, va, te = sp['train'], sp['val'], sp['test']
    pv, pt = first
    ncls = pv.shape[1] if len(pv) else pt.shape[1]
    P = np.zeros((len(y), ncls), np.float32)
    for j, (a, b) in enumerate(GroupKFold(n_groups).split(tr, y[tr], groups[tr])):
        (pb,), _ = gl_plus.fit_predict(X, y, tr[a], [tr[b]], seed, c, groups, threads=threads, log=lambda m: None)
        P[tr[b]] = pb
        log(f'stack: out-of-fold group {j + 1}/{n_groups} ({time.time() - t0:.0f} s)')
    keep = ~np.isin(va, tr)                  # --trainval: validation epochs are training epochs and keep their out-of-fold values
    P[va[keep]], P[te] = pv[keep], pt
    if save:
        np.savez_compressed(save, P=P.astype(np.float16), train=tr, val=va, test=te)
    Z = context(P, meta, K)
    clf = XGBClassifier(max_depth=4, n_estimators=300, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, n_jobs=threads,
                        random_state=seed, tree_method='hist')
    clf.fit(Z[tr], y[tr])
    out = tuple(clf.predict_proba(Z[e]).astype(np.float32) if len(e) else np.zeros((0, ncls), np.float32) for e in (va, te))
    rec = dict(K=K, oof_groups=n_groups, stage2=dict(max_depth=4, n_estimators=300, learning_rate=0.05, subsample=0.8,
               colsample_bytree=0.8), n_features=int(Z.shape[1]), seconds=round(time.time() - t0, 1))
    log(f'stack: second stage on {Z.shape[1]} probabilities (+/-{K} epochs) in {time.time() - t0:.0f} s')
    return out, rec


def hmm(proba, idx, tr, y, meta):
    """Forward-backward posteriors for the samples idx (whole sequences), from the classifier's probabilities proba (len(idx), K)."""
    s0, p = sequences(meta)
    K = proba.shape[1]
    trs = np.sort(tr)
    in_tr = np.zeros(len(y), bool)
    in_tr[trs] = True
    a = trs[(p[trs] < SEQ - 1)]
    a = a[in_tr[a + 1]]
    A = np.ones((K, K))
    np.add.at(A, (y[a], y[a + 1]), 1)
    A /= A.sum(1, keepdims=True)
    prior = np.bincount(y[trs], minlength=K) + 1.0
    prior /= prior.sum()
    e = np.clip(proba.astype(np.float64), 1e-6, 1) / prior
    out = np.zeros_like(e)
    order = np.lexsort((p[idx], s0[idx]))
    bounds = np.r_[0, np.flatnonzero(np.diff(s0[idx][order])) + 1, len(order)]
    for g0, g1 in zip(bounds[:-1], bounds[1:]):
        rows = order[g0:g1]
        E = e[rows]
        T = len(rows)
        al, be = np.zeros((T, K)), np.ones((T, K))
        al[0] = prior * E[0]
        al[0] /= al[0].sum()
        for t in range(1, T):
            al[t] = (al[t - 1] @ A) * E[t]
            al[t] /= al[t].sum()
        for t in range(T - 2, -1, -1):
            be[t] = A @ (E[t + 1] * be[t + 1])
            be[t] /= be[t].sum()
        g = al * be
        out[rows] = g / g.sum(1, keepdims=True)
    return out.astype(np.float32)


def add(X, gens, ds, meta, sp, fs_work, log=print):
    """X with the generated features of gens appended (ctx first, on the blocks; then ts, csp); returns (X, info)."""
    info = {}
    for g in gens:
        if g.startswith('ctx'):
            assert ds == 'SleepEDF', 'ctx is for Sleep-EDF-78 sequences'
            n0 = X.shape[1]
            X = context(np.asarray(X, np.float32), meta, int(g[3:]))
            info[g] = int(X.shape[1] - n0)
    extra = []
    if {'ts', 'csp', 'tcsp'} & set(gens):
        Xc, C, nb = load_fbcov(fs_work, ds)
        if 'ts' in gens:
            extra.append(tangent(Xc, C, nb, sp['train']))
            info['ts'] = int(extra[-1].shape[1])
        if 'csp' in gens:
            extra.append(csp(Xc, C, nb, sp['train'], sp['y']))
            info['csp'] = int(extra[-1].shape[1])
        if 'tcsp' in gens:
            Xt, W = load_fbcovt(fs_work, ds)
            extra.append(tcsp(Xt, C, nb, W, csp_filters(Xc, C, nb, sp['train'], sp['y'])))
            info['tcsp'] = int(extra[-1].shape[1])
    if 'xdn' in gens:
        E, C, T = load_erp(fs_work, ds)
        if X.shape[0] == 2 * E.shape[0]:                                 # fs_run.py --mirror: the mirrored windows follow
            E = np.concatenate([np.asarray(E), np.asarray(load_erp(fs_work, f'{ds}__mirror')[0])])
        extra.append(xdawn(E, C, T, sp['train'], sp['y'], sp['groups']))
        info['xdn'] = int(extra[-1].shape[1])
    if extra:
        X = np.concatenate([np.asarray(X, np.float32)] + extra, 1)
    log(f'generated: {info}')
    return X, info
