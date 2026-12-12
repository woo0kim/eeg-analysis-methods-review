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

Added 2026-12-08 (asked for by the user for the two settings below the top three; not in the default --kinds or any search):
  slb    sleep staging, per channel (Sleep-EDF-78): Welch (4-s Hann segments, 0.25 Hz) log10 absolute and relative power in 11 bands
         SLB (0.5-2 slow waves, 2-4 delta, 4-6, 6-8 theta, 8-10, 10-12 alpha, 12-14, 14-16 sigma / spindles, 16-20, 20-30 beta,
         30-45), three ratios (0.5-4 / 16-30, 4-8 / 8-12, 11-16 / (8-11 + 16-30)), 50 % and 95 % spectral edge, spectral entropy;
         over 2-s segments the relative sigma (11-16 Hz; max, std, 90th percentile), slow-wave (0.5-2 Hz; max, std) and alpha
         (8-12 Hz; max, std) power; log10 max and std of the signal below 2 Hz (slow-wave amplitude)            -> 37 * C
  mib    motor imagery, per channel (BCI-IV-2a): Welch (1-s Hann segments, 1 Hz) log10 absolute and relative power in 9 narrow bands
         MIB (4-8, 8-10, 10-12, 12-15, 15-18, 18-22, 22-26, 26-30, 30-40 Hz); the ERD time course: log10 mu (8-13) and beta
         (13-30 Hz) power of 1-s Hann windows stepped by 0.5 s, minus their mean over the window              -> 18 * C + 2 * C * W
  slp    sleep physiology, from the AASM scoring rules (Sleep-EDF-78: 0 Fpz-Cz, frontal; 1 Pz-Oz, occipital; 0.3-35 Hz, uV):
         slow waves (0.5-2 Hz waves between upward zero crossings): fraction of the epoch covered by waves over 50 / 75 / 100 / 140
         uV peak to peak (N3: >= 20 % at 75 uV, frontal) per channel, the count over 75 uV and the log largest, Fpz-Cz; K-complexes:
         isolated large waves (over 75 / 100 uV, both neighbouring waves under half as large), Fpz-Cz; spindles: runs of 0.5-2 s with
         the sigma (11-16 Hz) envelope (Hilbert, 0.1-s mean) over 2 / 3 / 4 times its median in the epoch, the longest run at 3
         times, runs of >= 0.5 s with the envelope over 10 / 15 uV, per channel; alpha vs theta (2-s segments): fraction with alpha (8-12 Hz)
         over theta (4-8 Hz), fraction with relative alpha over 0.3, the log alpha / theta ratio's mean / min / max per channel, log
         alpha Pz-Oz / Fpz-Cz; eye movements (frontal, 0.3-4 Hz): log frontal / occipital 0.3-2 Hz power, steep deflections (slope
         over 300 / 600 uV/s with amplitude over 40 uV within 0.5 s), the log steepest slope, the 0.3-2 Hz correlation of the two
         channels; sharp transients (2-8 Hz, isolated peaks over 40 uV) per channel; low-amplitude mixed frequency: log 2-8 Hz RMS, log
         broadband RMS and the fraction of 2-s segments under 15 / 25 uV RMS per channel; thresholds from the scoring rules and the
         spindle / slow-wave literature, none fitted to labels                                    -> 50
  mip    motor-imagery physiology (BCI-IV-2a): small Laplacians (the channel minus its four neighbours) at C3, C1, Cz, C2, C4, FCz,
         CPz; on them the 'mib' numbers (9 narrow bands, absolute and relative; mu / beta time course) and each trial's own mu peak
         (7-14 Hz) and beta peak (15-30 Hz): frequency and relative power around it; contrasts of Laplacian mu and beta log power,
         whole window and each 1-s step: C3 - C4 (hand laterality), Cz - (C3 + C4) / 2 (feet, vertex), (C5 + C6) / 2 - Cz
         (tongue, lateral; C5 / C6 have no full neighbourhood and are used as recorded)              -> 300
  fbcovt band covariances over time (BCI-IV-2a): fbcov's nine bands, each band-passed trial cut into 1-s windows stepped by 0.5 s,
         the covariance of each window (upper triangle with the diagonal); read only by fs_gen.py tcsp, never a block by itself
                                                                                           -> 9 * W * C (C + 1) / 2
  erp    (2026-12-10, round 4) the time-locked waveform: each channel band-passed 0.5-12 Hz (Butterworth order 4, zero phase) and
         kept every 8th sample (25 Hz); read only by fs_gen.py xdn (xDAWN spatial filters fitted on a run's training subjects), never a
         block by itself                                                                     -> C * T / 8
--mirror (2026-12-10, round 4, BCI-IV-2a): every kind computed on the left-right mirrored window (each channel replaced by its
homologous one, C3 <-> C4, FC1 <-> FC2, ...; midline channels unchanged), written to $FS_WORK/features/<dataset>__mirror; fs_run.py
--mirror adds the mirrored training windows with left- and right-hand labels swapped.
--crops N (2026-12-08, as ATCNet's sliding windows): every kind computed on N overlapping sub-windows of each window (--crop-sec long,
evenly spaced from the start to the end), written to $FS_WORK/features/<dataset>__crop<N>/<kind>/X.npy with N rows per window
(window-major); fs_run.py --crops N trains on every sub-window and averages the N predictions of each window.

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
KINDS3 = ('slb', 'mib', 'slp', 'mip', 'fbcovt', 'erp')                             # 2026-12-08 / 10, asked for by name only
LAP = {'C3': ('FC3', 'C5', 'C1', 'CP3'), 'C1': ('FC1', 'C3', 'CZ', 'CP1'), 'CZ': ('FCZ', 'C1', 'C2', 'CPZ'), 'C2': ('FC2', 'CZ', 'C4', 'CP2'),
       'C4': ('FC4', 'C2', 'C6', 'CP4'), 'FCZ': ('FZ', 'FC1', 'FC2', 'CZ'), 'CPZ': ('CZ', 'CP1', 'CP2', 'PZ')}
SLB = ((0.5, 2), (2, 4), (4, 6), (6, 8), (8, 10), (10, 12), (12, 14), (14, 16), (16, 20), (20, 30), (30, 45))
MIB = ((4, 8), (8, 10), (10, 12), (12, 15), (15, 18), (18, 22), (22, 26), (26, 30), (30, 40))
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


def fbcovt(x, fs):
    """(n, C, T) -> each FBANDS band's covariance in 1-s windows stepped by 0.5 s, (n, 9, W, C (C + 1) / 2)."""
    from scipy.signal import butter, sosfiltfilt
    n, C, T = x.shape
    iu = np.triu_indices(C)
    L1, step = int(fs), int(fs // 2)
    out = []
    for lo, hi in FBANDS:
        sos = butter(4, [lo, min(hi, 0.45 * fs)], btype='band', fs=fs, output='sos')
        xb = sosfiltfilt(sos, x, axis=-1)
        w = []
        for a in range(0, T - L1 + 1, step):
            s = xb[..., a:a + L1] - xb[..., a:a + L1].mean(-1, keepdims=True)
            w.append((np.einsum('nct,ndt->ncd', s, s) / L1)[:, iu[0], iu[1]])
        out.append(np.stack(w, 1))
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


def sleep_bands(x, fs):
    """(n, C, T) -> the 37 'slb' numbers per channel (n, C, 37)."""
    from scipy.signal import welch
    n, C, T = x.shape
    f, P = welch(x, fs, nperseg=min(T, int(4 * fs)), axis=-1)

    def band(lo, hi):
        return np.maximum(P[..., (f >= lo) & (f < hi)].sum(-1), 1e-30)
    m = (f >= 0.5) & (f <= 45)
    tot = np.maximum(P[..., m].sum(-1), 1e-30)
    bp = np.stack([band(lo, hi) for lo, hi in SLB], -1)
    ratios = np.stack([np.log10(band(0.5, 4) / band(16, 30)), np.log10(band(4, 8) / band(8, 12)),
                       np.log10(band(11, 16) / (band(8, 11) + band(16, 30)))], -1)
    p = np.maximum(P[..., m] / tot[..., None], 1e-30)
    fb, cum = f[m], np.cumsum(p, -1)
    sef50 = fb[np.minimum((cum < 0.5).sum(-1), len(fb) - 1)]
    sef95 = fb[np.minimum((cum < 0.95).sum(-1), len(fb) - 1)]
    sent = -(p * np.log(p)).sum(-1) / np.log(p.shape[-1])
    L2 = int(2 * fs)
    seg = x[..., :(T // L2) * L2].reshape(n, C, T // L2, L2)
    seg = seg - seg.mean(-1, keepdims=True)
    F = np.abs(np.fft.rfft(seg * np.hanning(L2), axis=-1)) ** 2
    fr = np.fft.rfftfreq(L2, 1 / fs)
    st = np.maximum(F[..., (fr >= 0.5) & (fr <= 30)].sum(-1), 1e-30)

    def srel(lo, hi):
        return F[..., (fr >= lo) & (fr < hi)].sum(-1) / st
    sig, swa, alp = srel(11, 16), srel(0.5, 2), srel(8, 12)
    segs = np.stack([sig.max(-1), sig.std(-1), np.percentile(sig, 90, axis=-1), swa.max(-1), swa.std(-1), alp.max(-1), alp.std(-1)], -1)
    ff = np.fft.rfftfreq(T, 1 / fs)
    lp = np.fft.irfft(np.fft.rfft(x - x.mean(-1, keepdims=True), axis=-1) * (ff < 2), n=T, axis=-1)
    amp = np.stack([_log(np.abs(lp).max(-1)), _log(lp.std(-1))], -1)
    return np.concatenate([np.log10(bp), bp / tot[..., None], ratios, sef50[..., None], sef95[..., None], sent[..., None], segs, amp], -1)


def mi_bands(x, fs):
    """(n, C, T) -> the 'mib' numbers (n, 18 C + 2 C W): narrow-band power of the window and the mu / beta time course."""
    from scipy.signal import welch
    n, C, T = x.shape
    f, P = welch(x, fs, nperseg=min(T, int(fs)), axis=-1)
    bp = np.stack([np.maximum(P[..., (f >= lo) & (f < hi)].sum(-1), 1e-30) for lo, hi in MIB], -1)
    win = np.concatenate([np.log10(bp), bp / bp.sum(-1, keepdims=True)], -1)
    L1, step = int(fs), int(fs // 2)
    seg = np.stack([x[..., s:s + L1] for s in range(0, T - L1 + 1, step)], 2)
    seg = seg - seg.mean(-1, keepdims=True)
    F = np.abs(np.fft.rfft(seg * np.hanning(L1), axis=-1)) ** 2
    fr = np.fft.rfftfreq(L1, 1 / fs)
    mu = np.log10(np.maximum(F[..., (fr >= 8) & (fr < 13)].sum(-1), 1e-30))
    be = np.log10(np.maximum(F[..., (fr >= 13) & (fr < 30)].sum(-1), 1e-30))
    tc = np.stack([mu - mu.mean(-1, keepdims=True), be - be.mean(-1, keepdims=True)], -1)
    return np.concatenate([win.reshape(n, -1), tc.reshape(n, -1)], 1)


def _bp(x, fs, lo, hi):
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(4, [lo, hi], btype='band', fs=fs, output='sos'), x, axis=-1)


def _runs(mask):
    """Lengths (samples) of the runs of True in a 1-D mask."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def _waves(sw):
    """Waves of a band-passed 1-D signal between upward zero crossings: (peak-to-peak, length in samples)."""
    up = np.flatnonzero((sw[:-1] < 0) & (sw[1:] >= 0)) + 1
    if len(up) < 2:
        return np.zeros(0), np.zeros(0, int)
    p2p = np.array([sw[a:b].max() - sw[a:b].min() for a, b in zip(up[:-1], up[1:])])
    return p2p, np.diff(up)


def sleep_phys(x, fs):
    """(n, 2, T) Sleep-EDF-78 epochs (Fpz-Cz, Pz-Oz; uV) -> the 50 'slp' numbers (n, 50)."""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d
    from scipy.signal import hilbert
    n, C, T = x.shape
    sw = _bp(x, fs, 0.5, 2.0)
    lf = _bp(x, fs, 0.3, 4.0)
    sg = _bp(x, fs, 11, 16)
    st = _bp(x, fs, 2, 8)
    env = uniform_filter1d(np.abs(hilbert(sg, axis=-1)), int(0.1 * fs), axis=-1)
    med = np.median(env, -1)
    L2 = int(2 * fs)
    seg = x[..., :(T // L2) * L2].reshape(n, C, T // L2, L2)
    G = np.abs(np.fft.rfft((seg - seg.mean(-1, keepdims=True)) * np.hanning(L2), axis=-1)) ** 2
    f2 = np.fft.rfftfreq(L2, 1 / fs)

    def gp(lo, hi):
        return np.maximum(G[..., (f2 >= lo) & (f2 < hi)].sum(-1), 1e-30)
    alpha, theta, tot = gp(8, 12), gp(4, 8), gp(0.5, 30)
    lat = np.log10(alpha / theta)
    rms2 = seg.std(-1)
    slope = np.abs(np.diff(lf[:, 0], axis=-1)) * fs                                 # frontal 0.3-4 Hz slope, uV/s
    p2p05 = (maximum_filter1d(lf[:, 0], int(0.5 * fs), axis=-1) - minimum_filter1d(lf[:, 0], int(0.5 * fs), axis=-1))[:, 1:]
    out = []
    for i in range(n):
        f = []
        for c in range(C):                                          # slow waves
            p2p, ln = _waves(sw[i, c])
            f += [ln[p2p > t].sum() / T for t in (50, 75, 100, 140)]
        p2p, ln = _waves(sw[i, 0])
        f += [float((p2p > 75).sum()), _log(p2p.max() if len(p2p) else 0.0)]
        big = []                                                    # K-complexes: isolated large waves, frontal
        for t in (75, 100):
            k = 0
            for j in range(len(p2p)):
                if p2p[j] > t and (j == 0 or p2p[j - 1] < p2p[j] / 2) and (j == len(p2p) - 1 or p2p[j + 1] < p2p[j] / 2):
                    k += 1
            big.append(float(k))
        f += big
        for c in range(C):                                          # spindles
            rs = []
            for k in (2, 3, 4):
                r = _runs(env[i, c] > k * med[i, c]) / fs
                rs.append(float(((r >= 0.5) & (r <= 2.0)).sum()))
            r3 = _runs(env[i, c] > 3 * med[i, c]) / fs
            f += rs + [float(r3.max() if len(r3) else 0.0)]
            f += [float((_runs(env[i, c] > t) >= int(0.5 * fs)).sum()) for t in (10, 15)]
        for c in range(C):                                          # alpha vs theta
            f += [float((alpha[i, c] > theta[i, c]).mean()), float((alpha[i, c] / tot[i, c] > 0.3).mean()),
                  float(lat[i, c].mean()), float(lat[i, c].min()), float(lat[i, c].max())]
        f.append(float(np.log10(alpha[i, 1].mean() / alpha[i, 0].mean())))
        lo0, lo1 = _bp(x[i], fs, 0.3, 2.0)                          # eye movements, frontal
        f.append(float(np.log10(max((lo0 ** 2).mean(), 1e-30) / max((lo1 ** 2).mean(), 1e-30))))
        f += [float(len(_runs((slope[i] > t) & (p2p05[i] > 40)))) for t in (300, 600)]
        f.append(_log(slope[i].max()))
        f.append(float(np.corrcoef(lo0, lo1)[0, 1]) if lo0.std() > 0 and lo1.std() > 0 else 0.0)
        for c in range(C):                                          # sharp transients
            a = np.abs(st[i, c])
            pk = np.flatnonzero((a[1:-1] > 40) & (a[1:-1] >= a[:-2]) & (a[1:-1] >= a[2:])) + 1
            f.append(float((np.diff(np.r_[-fs, pk]) > 0.5 * fs).sum()) if len(pk) else 0.0)
        for c in range(C):                                          # low-amplitude mixed frequency
            f += [_log(st[i, c].std()), _log(x[i, c].std()), float((rms2[i, c] < 15).mean()), float((rms2[i, c] < 25).mean())]
        out.append(f)
    return np.asarray(out, np.float64)


def mi_phys(x, fs, names):
    """(n, C, T) BCI-IV-2a trials, channel names -> the 300 'mip' numbers (n, 300)."""
    from scipy.signal import welch
    ix = {nm: i for i, nm in enumerate(names)}
    lap = np.stack([x[:, ix[c]] - x[:, [ix[k] for k in nb]].mean(1) for c, nb in LAP.items()], 1)      # (n, 7, T)
    n, C, T = lap.shape
    mib = mi_bands(lap, fs)                                                                        # 126 + 98
    f, P = welch(lap, fs, nperseg=min(T, int(2 * fs)), axis=-1)
    tot = np.maximum(P[..., (f >= 4) & (f <= 40)].sum(-1), 1e-30)
    peaks = []
    for lo, hi, w in ((7, 14, 1.5), (15, 30, 3.0)):
        m = (f >= lo) & (f <= hi)
        pf = f[m][P[..., m].argmax(-1)]                                                            # (n, 7)
        pw = np.stack([[P[i, c, (f >= pf[i, c] - w) & (f <= pf[i, c] + w)].sum() for c in range(C)] for i in range(n)])
        peaks += [pf, np.log10(np.maximum(pw, 1e-30) / tot)]
    L1, step = int(fs), int(fs // 2)
    raw = {k: x[:, ix[k]] for k in ('C5', 'C6')}

    def bandlog(sig, lo, hi):                                                                      # window + 1-s steps: (n, 1 + W)
        fw, Pw = welch(sig, fs, nperseg=min(T, int(fs)), axis=-1)
        s = np.stack([sig[..., a:a + L1] for a in range(0, T - L1 + 1, step)], -2)
        Fs = np.abs(np.fft.rfft((s - s.mean(-1, keepdims=True)) * np.hanning(L1), axis=-1)) ** 2
        fs_ = np.fft.rfftfreq(L1, 1 / fs)
        w = np.log10(np.maximum(Pw[..., (fw >= lo) & (fw < hi)].sum(-1), 1e-30))
        t = np.log10(np.maximum(Fs[..., (fs_ >= lo) & (fs_ < hi)].sum(-1), 1e-30))
        return np.concatenate([w[..., None], t], -1)
    li = list(LAP)
    con = []
    for lo, hi in ((8, 13), (13, 30)):
        c3, c4, cz = (bandlog(lap[:, li.index(k)], lo, hi) for k in ('C3', 'C4', 'CZ'))
        c56 = (bandlog(raw['C5'], lo, hi) + bandlog(raw['C6'], lo, hi)) / 2
        con += [c3 - c4, cz - (c3 + c4) / 2, c56 - cz]
    return np.concatenate([mib] + [p for p in peaks] + con, 1)


def compute(x, fs, kinds, L, pairs, names=None):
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
    if 'slb' in kinds:
        out['slb'] = sleep_bands(x, fs).reshape(n, -1)
    if 'mib' in kinds:
        out['mib'] = mi_bands(x, fs)
    if 'slp' in kinds:
        out['slp'] = sleep_phys(x, fs)
    if 'mip' in kinds:
        out['mip'] = mi_phys(x, fs, names)
    if 'fbcovt' in kinds:
        out['fbcovt'] = fbcovt(x, fs).reshape(n, -1)
    if 'erp' in kinds:
        out['erp'] = erp(x, fs)
    return {k: np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32) for k, v in out.items()}


def erp(x, fs):
    """(n, C, T) -> the time-locked waveform, 0.5-12 Hz, every 8th sample: (n, C * ceil(T / 8))."""
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, [0.5, 12], btype='band', fs=fs, output='sos')
    return sosfiltfilt(sos, x, axis=-1)[..., ::8].reshape(x.shape[0], -1)


def mirror_perm(names):
    """Channel order of the left-right mirrored montage: odd 10-20 numbers (left) <-> the next even one (right); midline kept."""
    ix = {nm: i for i, nm in enumerate(names)}
    perm = []
    for nm in names:
        m = re.match(r'^([A-Z]+)(\d+)$', nm)
        if not m:
            perm.append(ix[nm])
            continue
        k = int(m.group(2))
        partner = f'{m.group(1)}{k + 1 if k % 2 else k - 1}'
        assert partner in ix, (nm, partner)
        perm.append(ix[partner])
    return np.array(perm)


def crops(x, N, L):
    """(n, C, T) -> (n * N, C, L): N sub-windows of L samples, evenly spaced, window-major."""
    offs = np.linspace(0, x.shape[-1] - L, N).round().astype(int)
    return np.stack([x[..., o:o + L] for o in offs], 1).reshape(-1, x.shape[1], L)


def work(idx):
    x = SRC.window(np.asarray(idx))
    if CFG.get('perm') is not None:
        x = x[:, CFG['perm']]
    if CFG['crops']:
        x = crops(x, CFG['crops'], CFG['crop_len'])
    return idx, compute(x, SRC.fs, CFG['kinds'], CFG['level'], CFG['pairs'], CFG['names'])


def main():
    global SRC, CFG
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--kinds', default=','.join(KINDS))
    ap.add_argument('--chunk', type=int, default=64)
    ap.add_argument('--crops', type=int, default=0, help='N overlapping sub-windows per window (written to <dataset>__crop<N>)')
    ap.add_argument('--crop-sec', type=float, default=3.0)
    ap.add_argument('--mirror', action='store_true', help='the left-right mirrored windows (written to <dataset>__mirror)')
    a = ap.parse_args()
    t0 = time.time()
    SRC = datasets.get(a.dataset)
    x0 = SRC.window([0])
    getattr(SRC, 'close', lambda: None)()
    C, T = x0.shape[1:]
    N = a.crops
    if N:
        T = int(round(a.crop_sec * SRC.fs))
        x0 = crops(x0, N, T)[:1]
    out_ds = f'{a.dataset}__crop{N}' if N else a.dataset
    assert not (a.mirror and N), '--mirror and --crops are not combined'
    if a.mirror:
        out_ds = f'{a.dataset}__mirror'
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
    CFG = dict(kinds=kinds, level=L, pairs=pairs, names=[str(nm).upper() for nm in names], crops=N, crop_len=T,
               perm=mirror_perm([str(nm).upper() for nm in names]) if a.mirror else None)
    if a.mirror:
        x0 = x0[:, CFG['perm']]
    probe = compute(x0, SRC.fs, kinds, L, pairs, CFG['names'])
    dims = {k: v.shape[1] for k, v in probe.items()}
    rows = len(SRC) * max(N, 1)
    print(f'{out_ds}: {len(SRC)} windows{f" x {N} sub-windows" if N else ""}, {C} channels x {T} at {SRC.fs} Hz, S = {S}, DWT level {L}, '
          f'{len(pairs)} pairs; dims {dims}; skipped {skipped}', flush=True)
    mm = {}
    for k in kinds:
        d = os.path.join(FS_WORK, 'features', out_ds, k)
        os.makedirs(d, exist_ok=True)
        mm[k] = np.lib.format.open_memmap(os.path.join(d, 'X.npy.part'), mode='w+', dtype=np.float32, shape=(rows, dims[k]))
    chunks = [np.arange(s, min(s + a.chunk, len(SRC))) for s in range(0, len(SRC), a.chunk)]
    import multiprocessing as mp
    t1 = time.time()
    with mp.get_context('fork').Pool(a.workers) as p:
        for i, (idx, f) in enumerate(p.imap(work, chunks)):
            rws = (np.asarray(idx)[:, None] * N + np.arange(N)).ravel() if N else idx
            for k in kinds:
                mm[k][rws] = f[k]
            if i % max(1, len(chunks) // 10) == 0:
                print(f'  {idx[-1] + 1}/{len(SRC)} ({time.time() - t1:.0f} s)', flush=True)
    for k in kinds:
        mm[k].flush()
        del mm[k]
        d = os.path.join(FS_WORK, 'features', out_ds, k)
        os.replace(os.path.join(d, 'X.npy.part'), os.path.join(d, 'X.npy'))
        json.dump(dict(dataset=a.dataset, kind=k, n=rows, n_features=dims[k], crops=N, channels=names, fs=SRC.fs, samples=int(T),
                       seconds_per_window=S, dwt_level=L, pairs=[[names[i], names[j]] for i, j in pairs],
                       **(dict(fbands=FBANDS, n_channels=int(C)) if k in ('fbcov', 'fbcovt') else {}),
                       **(dict(n_steps=len(range(0, T - int(SRC.fs) + 1, int(SRC.fs // 2)))) if k == 'fbcovt' else {}),
                       **(dict(n_channels=int(C), n_times=int(-(-T // 8))) if k == 'erp' else {}), mirrored=bool(a.mirror),
                       extract_seconds=round(time.time() - t1, 1), workers=a.workers),
                  open(os.path.join(d, 'info.json'), 'w'), indent=1)
    sf = os.path.join(FS_WORK, 'features', out_ds, 'extract_summary.json')
    old = json.load(open(sf)) if os.path.exists(sf) else {}                    # a later call with other kinds adds to the summary
    runs = old.get('runs', [dict(kinds=old['kinds'], skipped=old.get('skipped', {}), seconds=old.get('seconds'))] if old else [])
    runs.append(dict(kinds=kinds, skipped=skipped, seconds=round(time.time() - t0, 1)))
    json.dump(dict(dataset=a.dataset, kinds=sorted({k for r in runs for k in r['kinds']}),
                   skipped={k: v for r in runs for k, v in r['skipped'].items()}, runs=runs), open(sf, 'w'), indent=1)
    print(f'{out_ds} done in {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
