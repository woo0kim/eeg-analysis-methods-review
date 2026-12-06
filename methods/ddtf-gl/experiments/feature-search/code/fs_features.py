"""New feature families for dDTF-GL, for the feature search (nothing in the repository or $GL_WORK is written).

  python fs_features.py <dataset> [--workers 12] [--kinds wav,wavt,...]

Every window x (C, T) at fs Hz of the dataset, in the order of the existing feature caches (datasets.py, as extract.py), gives one row
per kind. S = whole seconds in the window (1-s segments); bands = DGCNN's five (spectral.BANDS: 1-3, 4-7, 8-13, 14-30, 31-50 Hz).

  wav    DWT (db4, periodization) down to the level whose approximation band ends at or below ~4 Hz (200 Hz: level 5, 0-3.1 Hz;
         128 Hz: level 4, 0-4 Hz; capped by the window length); per channel and sub-band: log10 mean energy, relative energy,
         kurtosis of the coefficients                                                     -> 3 * C * (L + 1)
  wavt   log10 mean energy of each sub-band's coefficients in each of S equal parts (time-resolved wavelet energy) -> C * (L + 1) * S
  wava   the approximation coefficients themselves: the slow, time-locked waveform below ~4 Hz -> C * ceil(T / 2^L)
  ratio  log10 power ratio of every pair of the five bands, per channel, whole window   -> 10 * C
  rtime  log10 band power of each 1-s segment minus that of the whole window (change within the window; S > 1 only) -> 5 * C * S
  asym   log10 band power, left minus right, for homologous pairs (odd vs even 10-20 numbers, e.g. C3 / C4), whole window and
         each 1-s segment                                                                  -> 5 * P * (1 + S)   (P >= 1 only)
  stat   per channel, whole window: log10 variance, skewness, kurtosis, Hjorth mobility, Hjorth complexity, log10 line length,
         zero-crossing rate, log10 peak-to-peak                                            -> 8 * C
  statt  log10 variance, Hjorth mobility and complexity of each 1-s segment               -> 3 * C * S
  coh    magnitude-squared coherence of every channel pair, mean over each band's bins (Welch: Hann segments of 1 s, 0.5 s for
         windows shorter than 2 s, 50 % overlap)                                           -> 5 * C (C - 1) / 2
  icoh   |imaginary part of coherency| of every pair and band (blind to zero-lag volume conduction) -> 5 * C (C - 1) / 2

Added 2026-12-04 (the per-dataset set's extension, fs_improve.py; not in the default --kinds, not in the 14-block search):
  ent    per channel, whole window: spectral entropy, 95 % spectral edge, spectral centroid (Welch, 0.5-45 Hz), aperiodic 1/f exponent
         and offset (log-log fit 2-40 Hz without 7-14 Hz), permutation entropy (order 3, delay 1 and 4), Higuchi (k <= 10), Katz and
         Petrosian fractal dimensions                                                      -> 10 * C
  wpli   weighted phase lag index of every channel pair and band (Welch segments as coh; |mean Im| / mean |Im| over segments, the
         denominator floored at 1e-3 of mean |cross-spectrum|; then the band's bins averaged; blind to zero-lag volume conduction)                  -> 5 * C (C - 1) / 2
  fbcov  covariance of the band-passed window (Butterworth order 4, zero phase) in nine bands FBANDS (1-4, 4-8, ..., 32-40 Hz), the
         upper triangle with the diagonal; read only by fs_gen.py (tangent-space and CSP features, fitted on a run's training
         subjects), never a block by itself                                                -> 9 * C (C + 1) / 2

Writes $FS_WORK/features/<dataset>/<kind>/X.npy (n, F) float32 and info.json.
"""
import argparse
import json
import os
import re
import sys
import time

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):      # one BLAS thread per worker process
    os.environ[_k] = '1'
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.expanduser(os.environ.get('FS_BASE', os.path.join(HERE, '../../../code')))
sys.path.insert(0, BASE)
import datasets  # noqa: E402
import spectral  # noqa: E402

FS_WORK = os.path.expanduser(os.environ.get('FS_WORK', '~/gl-feature-search'))
KINDS = ('wav', 'wavt', 'wava', 'ratio', 'rtime', 'asym', 'stat', 'statt', 'coh', 'icoh')
KINDS2 = ('ent', 'wpli', 'fbcov')                                                  # 2026-12-04, asked for by name only
FBANDS = ((1, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32), (32, 40))
BANDS = spectral.BANDS
# SEED's channel order, from the dataset's own file ~/data/SEED/channel_62_pos.locs (the LMDBs keep the 62 channels in this order)
SEED_NAMES = ('Fp1 Fpz Fp2 AF3 AF4 F7 F5 F3 F1 Fz F2 F4 F6 F8 FT7 FC5 FC3 FC1 FCz FC2 FC4 FC6 FT8 T7 C5 C3 C1 Cz C2 C4 C6 T8 TP7 CP5 '
              'CP3 CP1 CPz CP2 CP4 CP6 TP8 P7 P5 P3 P1 Pz P2 P4 P6 P8 PO7 PO5 PO3 POz PO4 PO6 PO8 CB1 O1 Oz O2 CB2').split()
SRC, CFG = None, None


def channel_names(src):
    ch = list(src.map_channels())
    return SEED_NAMES[:len(ch)] if src.name in ('SEED', 'SEED-V') else ch


def homologous_pairs(names):
    idx = {c.upper(): i for i, c in enumerate(names)}
    out = []
    for c, i in idx.items():
        m = re.fullmatch(r'([A-Z]+)(\d+)', c)
        if m and int(m.group(2)) % 2 == 1 and f'{m.group(1)}{int(m.group(2)) + 1}' in idx:
            out.append((i, idx[f'{m.group(1)}{int(m.group(2)) + 1}']))
    return sorted(out)


def dwt_level(fs, T):
    import pywt
    want = int(np.ceil(np.log2(fs / 8.0)))                 # approximation band 0 .. fs / 2^(L+1) <= 4 Hz
    return max(1, min(want, pywt.dwt_max_level(T, pywt.Wavelet('db4').dec_len)))


def _kurt(c):
    c = c - c.mean(-1, keepdims=True)
    v = (c ** 2).mean(-1)
    return (c ** 4).mean(-1) / np.maximum(v ** 2, 1e-30)


def _skew(c):
    c = c - c.mean(-1, keepdims=True)
    v = (c ** 2).mean(-1)
    return (c ** 3).mean(-1) / np.maximum(v ** 1.5, 1e-30)


def _log(v):
    return np.log10(np.maximum(v, 1e-20))


def _hjorth(x):
    dx, ddx = np.diff(x, axis=-1), np.diff(x, n=2, axis=-1)
    v0, v1, v2 = x.var(-1), dx.var(-1), ddx.var(-1)
    mob = np.sqrt(v1 / np.maximum(v0, 1e-30))
    comp = np.sqrt(v2 / np.maximum(v1, 1e-30)) / np.maximum(mob, 1e-30)
    return v0, mob, comp


def coherency(x, fs):
    """(n, C, T) -> MSC and |imaginary coherency| per channel pair and band, each (n, P, 5)."""
    n, C, T = x.shape
    L = int(fs) if T >= 2 * fs else int(fs // 2)
    starts = list(range(0, T - L + 1, L // 2))
    w = np.hanning(L)
    seg = np.stack([x[..., s:s + L] for s in starts], 2)
    seg = seg - seg.mean(-1, keepdims=True)
    F = np.fft.rfft(seg * w, axis=-1)                      # (n, C, K, nf)
    f = np.fft.rfftfreq(L, 1 / fs)
    iu = np.triu_indices(C, 1)
    msc, ic = [], []
    for _, lo, hi in BANDS:
        m = (f >= lo) & (f <= min(hi, fs / 2))
        if not m.any():
            msc.append(np.zeros((n, len(iu[0])))), ic.append(np.zeros((n, len(iu[0]))))
            continue
        Fb = F[..., m].astype(np.complex64)
        S = np.einsum('nikb,njkb->nijb', Fb, Fb.conj()) / len(starts)
        d = np.real(np.einsum('niib->nib', S))
        coh = S / np.sqrt(d[:, :, None, :] * d[:, None, :, :] + 1e-30)
        msc.append((np.abs(coh) ** 2).mean(-1)[:, iu[0], iu[1]])
        ic.append(np.abs(coh.imag).mean(-1)[:, iu[0], iu[1]])
    return np.stack(msc, -1), np.stack(ic, -1)


def _segments(x, fs):
    n, C, T = x.shape
    L = int(fs) if T >= 2 * fs else int(fs // 2)
    seg = np.stack([x[..., s:s + L] for s in range(0, T - L + 1, L // 2)], 2)
    seg = seg - seg.mean(-1, keepdims=True)
    return np.fft.rfft(seg * np.hanning(L), axis=-1), np.fft.rfftfreq(L, 1 / fs)       # (n, C, K, nf)


def wpli(x, fs):
    """(n, C, T) -> wPLI per channel pair and band (n, P, 5)."""
    n, C, _ = x.shape
    F, f = _segments(x, fs)
    iu = np.triu_indices(C, 1)
    out = []
    for _, lo, hi in BANDS:
        m = (f >= lo) & (f <= min(hi, fs / 2))
        if not m.any():
            out.append(np.zeros((n, len(iu[0]))))
            continue
        Fb = F[..., m].astype(np.complex64)
        S = Fb[:, iu[0]] * Fb[:, iu[1]].conj()                                          # (n, P, K, nb)
        # the denominator is floored at 1e-3 of the summed |cross-spectrum|: coupling with a phase lag under ~0.06 degrees (zero lag,
        # volume conduction, rounding noise) reads as 0 instead of an arbitrary ratio of rounding errors
        w = np.abs(S.imag.sum(2)) / np.maximum(np.abs(S.imag).sum(2), 1e-3 * np.abs(S).sum(2) + 1e-30)   # (n, P, nb)
        out.append(w.mean(-1))
    return np.stack(out, -1)


def fbcov(x, fs):
    """(n, C, T) -> upper triangle (with the diagonal) of each FBANDS band's covariance, (n, 9, C (C + 1) / 2)."""
    from scipy.signal import butter, sosfiltfilt
    n, C, T = x.shape
    iu = np.triu_indices(C)
    out = []
    for lo, hi in FBANDS:
        sos = butter(4, [lo, min(hi, 0.45 * fs)], btype='band', fs=fs, output='sos')
        xb = sosfiltfilt(sos, x, axis=-1)
        xb = xb - xb.mean(-1, keepdims=True)
        out.append((np.einsum('nct,ndt->ncd', xb, xb) / T)[:, iu[0], iu[1]])
    return np.stack(out, 1)


def entropy_fd(x, fs):
    """(n, C, T) -> the ten 'ent' numbers per channel (n, C, 10)."""
    from scipy.signal import welch
    n, C, T = x.shape
    f, P = welch(x, fs, nperseg=min(T, int(2 * fs)), axis=-1)
    m = (f >= 0.5) & (f <= min(45, 0.45 * fs))
    fb, Pb = f[m], np.maximum(P[..., m], 1e-30)
    p = Pb / Pb.sum(-1, keepdims=True)
    sent = -(p * np.log(p)).sum(-1) / np.log(p.shape[-1])
    sef = fb[np.minimum((np.cumsum(p, -1) < 0.95).sum(-1), len(fb) - 1)]
    cen = (p * fb).sum(-1)
    a = (f >= 2) & (f <= min(40, 0.45 * fs)) & ~((f >= 7) & (f <= 14))
    lf, lp = np.log10(f[a]), np.log10(np.maximum(P[..., a], 1e-30))
    slope = ((lf - lf.mean()) * (lp - lp.mean(-1, keepdims=True))).sum(-1) / ((lf - lf.mean()) ** 2).sum()
    off = lp.mean(-1) - slope * lf.mean()

    def perm(d):
        a0, a1, a2 = x[..., :-2 * d], x[..., d:-d], x[..., 2 * d:]
        code = (a0 < a1).astype(np.int8) + 2 * (a1 < a2) + 4 * (a0 < a2)
        q = np.stack([(code == k).mean(-1) for k in range(8)], -1)
        return -(q * np.log(np.maximum(q, 1e-30))).sum(-1) / np.log(6)

    def higuchi(kmax=10):
        lk = []
        for k in range(1, kmax + 1):
            ls = []
            for m0 in range(k):
                sub = x[..., m0::k]
                if sub.shape[-1] < 2:
                    continue
                ls.append(np.abs(np.diff(sub, axis=-1)).sum(-1) * (T - 1) / ((sub.shape[-1] - 1) * k) / k)
            lk.append(np.log(np.mean(ls, 0)))
        lx = np.log(1.0 / np.arange(1, kmax + 1))
        ly = np.stack(lk, -1)
        return ((lx - lx.mean()) * (ly - ly.mean(-1, keepdims=True))).sum(-1) / ((lx - lx.mean()) ** 2).sum()

    dx = np.diff(x, axis=-1)
    Ltot = np.abs(dx).sum(-1)
    dmax = np.abs(x - x[..., :1]).max(-1)
    nn = T - 1
    katz = np.log10(nn) / (np.log10(nn) + np.log10(np.maximum(dmax, 1e-30) / np.maximum(Ltot, 1e-30)))
    nd = (np.diff(np.signbit(dx), axis=-1) != 0).sum(-1)
    pet = np.log10(T) / (np.log10(T) + np.log10(T / (T + 0.4 * nd)))
    return np.stack([sent, sef, cen, -slope, off, perm(1), perm(4), higuchi(), katz, pet], -1)


def compute(x, fs, kinds, L, pairs):
    """One chunk of windows (n, C, T) -> {kind: (n, F)}."""
    import pywt
    x = x.astype(np.float64)
    n, C, T = x.shape
    S = max(1, int(T // fs))
    out = {}
    if {'wav', 'wavt', 'wava'} & set(kinds):
        co = pywt.wavedec(x, 'db4', level=L, mode='periodization', axis=-1)      # [cA_L, cD_L, ..., cD_1]
        E = np.stack([(c ** 2).mean(-1) for c in co], -1)                       # (n, C, L + 1)
        if 'wav' in kinds:
            rel = E / np.maximum(E.sum(-1, keepdims=True), 1e-30)
            K = np.stack([_kurt(c) for c in co], -1)
            out['wav'] = np.concatenate([_log(E), rel, K], -1).reshape(n, -1)
        if 'wavt' in kinds:
            out['wavt'] = np.stack([np.stack([_log((p ** 2).mean(-1)) for p in np.array_split(c, S, axis=-1)], -1) for c in co],
                                   2).reshape(n, -1)
        if 'wava' in kinds:
            out['wava'] = co[0].reshape(n, -1)
    if {'ratio', 'rtime', 'asym'} & set(kinds):
        lw = _log(spectral.band_power(x, fs))                                   # (n, C, 5)
        if 'ratio' in kinds:
            iu = np.triu_indices(len(BANDS), 1)
            out['ratio'] = (lw[..., iu[0]] - lw[..., iu[1]]).reshape(n, -1)
        if {'rtime', 'asym'} & set(kinds):
            ls = spectral.segment_power(x, fs).astype(np.float64)               # (n, C, S, 5) log10
            if 'rtime' in kinds:
                out['rtime'] = (ls - lw[:, :, None, :]).reshape(n, -1)
            if 'asym' in kinds:
                li, ri = [p[0] for p in pairs], [p[1] for p in pairs]
                out['asym'] = np.concatenate([(lw[:, li] - lw[:, ri]).reshape(n, -1), (ls[:, li] - ls[:, ri]).reshape(n, -1)], 1)
    if 'stat' in kinds:
        v0, mob, comp = _hjorth(x)
        xc = x - x.mean(-1, keepdims=True)
        zcr = (np.diff(np.signbit(xc), axis=-1) != 0).mean(-1)
        ll = np.abs(np.diff(x, axis=-1)).mean(-1)
        p2p = x.max(-1) - x.min(-1)
        out['stat'] = np.stack([_log(v0), _skew(x), _kurt(x), mob, comp, _log(ll), zcr, _log(p2p)], -1).reshape(n, -1)
    if 'statt' in kinds:
        seg = x[..., :int(S * fs)].reshape(n, C, S, int(fs))
        v0, mob, comp = _hjorth(seg)
        out['statt'] = np.stack([_log(v0), mob, comp], -1).reshape(n, -1)
    if {'coh', 'icoh'} & set(kinds):
        msc, ic = coherency(x, fs)
        if 'coh' in kinds:
            out['coh'] = msc.reshape(n, -1)
        if 'icoh' in kinds:
            out['icoh'] = ic.reshape(n, -1)
    if 'ent' in kinds:
        out['ent'] = entropy_fd(x, fs).reshape(n, -1)
    if 'wpli' in kinds:
        out['wpli'] = wpli(x, fs).reshape(n, -1)
    if 'fbcov' in kinds:
        out['fbcov'] = fbcov(x, fs).reshape(n, -1)
    return {k: np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32) for k, v in out.items()}


def work(idx):
    x = SRC.window(np.asarray(idx))
    return idx, compute(x, SRC.fs, CFG['kinds'], CFG['level'], CFG['pairs'])


def main():
    global SRC, CFG
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--kinds', default=','.join(KINDS))
    ap.add_argument('--chunk', type=int, default=64)
    a = ap.parse_args()
    t0 = time.time()
    SRC = datasets.get(a.dataset)
    x0 = SRC.window([0])
    getattr(SRC, 'close', lambda: None)()
    C, T = x0.shape[1:]
    S = max(1, int(T // SRC.fs))
    names = channel_names(SRC)
    pairs = homologous_pairs(names)
    kinds = [k for k in a.kinds.split(',') if k]
    skipped = {}
    if S == 1:
        for k in ('rtime', 'wavt', 'statt'):
            if k in kinds:
                kinds.remove(k), skipped.update({k: 'one-second windows: no within-window segments'})
    if not pairs and 'asym' in kinds:
        kinds.remove('asym'), skipped.update(asym='no homologous left / right channel pairs')
    if C < 2:
        for k in ('coh', 'icoh', 'wpli', 'fbcov'):
            if k in kinds:
                kinds.remove(k), skipped.update({k: 'one channel'})
    L = dwt_level(SRC.fs, T)
    CFG = dict(kinds=kinds, level=L, pairs=pairs)
    probe = compute(x0, SRC.fs, kinds, L, pairs)
    dims = {k: v.shape[1] for k, v in probe.items()}
    print(f'{a.dataset}: {len(SRC)} windows, {C} channels x {T} at {SRC.fs} Hz, S = {S}, DWT level {L}, {len(pairs)} pairs; '
          f'dims {dims}; skipped {skipped}', flush=True)
    mm = {}
    for k in kinds:
        d = os.path.join(FS_WORK, 'features', a.dataset, k)
        os.makedirs(d, exist_ok=True)
        mm[k] = np.lib.format.open_memmap(os.path.join(d, 'X.npy.part'), mode='w+', dtype=np.float32, shape=(len(SRC), dims[k]))
    chunks = [np.arange(s, min(s + a.chunk, len(SRC))) for s in range(0, len(SRC), a.chunk)]
    import multiprocessing as mp
    t1 = time.time()
    with mp.get_context('fork').Pool(a.workers) as p:
        for i, (idx, f) in enumerate(p.imap(work, chunks)):
            for k in kinds:
                mm[k][idx] = f[k]
            if i % max(1, len(chunks) // 10) == 0:
                print(f'  {idx[-1] + 1}/{len(SRC)} ({time.time() - t1:.0f} s)', flush=True)
    for k in kinds:
        mm[k].flush()
        del mm[k]
        d = os.path.join(FS_WORK, 'features', a.dataset, k)
        os.replace(os.path.join(d, 'X.npy.part'), os.path.join(d, 'X.npy'))
        json.dump(dict(dataset=a.dataset, kind=k, n=len(SRC), n_features=dims[k], channels=names, fs=SRC.fs, samples=int(T),
                       seconds_per_window=S, dwt_level=L, pairs=[[names[i], names[j]] for i, j in pairs],
                       **(dict(fbands=FBANDS, n_channels=int(C)) if k == 'fbcov' else {}),
                       extract_seconds=round(time.time() - t1, 1), workers=a.workers),
                  open(os.path.join(d, 'info.json'), 'w'), indent=1)
    sf = os.path.join(FS_WORK, 'features', a.dataset, 'extract_summary.json')
    old = json.load(open(sf)) if os.path.exists(sf) else {}                    # a later call with other kinds adds to the summary
    runs = old.get('runs', [dict(kinds=old['kinds'], skipped=old.get('skipped', {}), seconds=old.get('seconds'))] if old else [])
    runs.append(dict(kinds=kinds, skipped=skipped, seconds=round(time.time() - t0, 1)))
    json.dump(dict(dataset=a.dataset, kinds=sorted({k for r in runs for k in r['kinds']}),
                   skipped={k: v for r in runs for k, v in r['skipped'].items()}, runs=runs), open(sf, 'w'), indent=1)
    print(f'{a.dataset} done in {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
