"""The FLOP model of the dDTF-GL feature-search variants (inference, per sample), shared by tools/flops_gl.py (the compute table of
SUMMARY.md, the reports) and fs_cheap.py (the nested search's cost-aware selection). Conventions of tools/count_flops.py: 2 FLOPs per
multiply-add; FFT 2.5 n log2 n; the dDTF maps as count_flops.ddtf_maps(); LNT 16 per output; LDA / linear SVM 2 per selected feature and
output; RBF SVM bounded above by every training sample as a support vector (1,000 above 8,000); trees one comparison per level. Only the
feature types a configuration uses are counted, work shared between them once, a used block whole (DFT and AXB drop numbers after it is
computed). Per channel and window (C channels, T samples at fs, S = T // fs segments): DWT (db4, both filters) 32 T plus 8 T for the
wavelet blocks' energies; window FFT 2.5 T log2 T and segment FFTs S * 2.5 fs log2 fs plus 2 per bin; stat 20 T, statt 10 T; ent Welch
(2-s segments) + 60 T; Welch spectra K * 2.5 L log2 L per channel and 8 per complex multiply-add per pair, segment and bin up to 50 Hz
(coh, icoh, wpli share them); fbcov / ts / csp: 9 band-pass filters (80 T per channel), band covariances 2 C^2 T, tangent space 14 C^3
per band, CSP 2 C^2 per filter; ctx (Sleep-EDF-78): no new feature work; hmm: negligible.
Added 2026-12-10 (fs_improve2.py's sleep blocks): slb Welch (4-s segments, half overlap) + 2 FFTs (the signal below 2 Hz) + T; slp
5 band-pass filters (80 T each) + Hilbert (2 FFTs) + 20 T (waves, runs, slopes); the 2-s segment FFTs both use, once; stk<K> (and
fs_stage2.py's longer context): a second XGBoost, n_estimators x classes trees of its depth, on the neighbours' first-stage
probabilities, which are computed for those epochs anyway. Round 4 (BCI-IV-2a): xdn one band-pass filter per channel (80 T), the
xDAWN projection 2 C F T/8 (F = 8 filters) and the template correlations (6 F T/8 per class); mirror is training only (no inference cost).
"""
import math

PIPE = {'BCIC-IV-2a': 'BCI-IV-2a', 'PhysioNet-MI': 'PhysioNet-MI', 'Mumtaz2016': 'Mumtaz2016', 'MentalArithmetic': 'MentalArithmetic',
        'SleepEDF': 'Sleep-EDF-78', 'SEED': 'SEED', 'SEED-V': 'SEED-V', 'STEW-rest': 'STEW', 'STEW-rating3': 'STEW'}
DDTF = {'BCI-IV-2a': (21, 800, 200, 12), 'PhysioNet-MI': (63, 800, 200, 4), 'Mumtaz2016': (19, 1000, 200, 17),
        'MentalArithmetic': (20, 1000, 200, 16), 'SEED': (62, 200, 200, 1), 'SEED-V': (62, 200, 200, 1), 'STEW': (14, 512, 128, 8),
        'Sleep-EDF-78': (2, 6000, 200, 9)}           # as tools/count_flops.py
MODELS = ('ddtf-gl-shared', 'ddtf-gl-pd', 'ddtf-gl-mi', 'ddtf-gl-pdx')


def ddtf_maps(pipe):
    C, T, fs, p = DDTF[pipe]
    n, q = T - p, C * p
    fit = 2 * n * q * q + (2 / 3) * q ** 3 + 2 * n * q * C + 2 * n * C * C
    nf = int(fs // 2)
    return fit + nf * (8 * p * C * C + 8 * C ** 3 + 2 * 8 * C ** 3)


def fft(n):
    return 2.5 * n * math.log2(n)


def features(pipe, blocks, gens):
    """FLOPs of computing the blocks (and the generated features) for one window; {part: FLOPs}."""
    C, T, fs, _ = DDTF[pipe]
    S = max(1, T // fs)
    b = set(blocks)
    out = {}
    if b & {'ddtf', 'graph'}:
        out['dDTF maps'] = ddtf_maps(pipe)
    if b & {'spec', 'ratio', 'asym', 'rtime'}:
        out['band power (window FFT)'] = C * (fft(T) + T)
    if b & {'spect', 'rtime', 'asym'} and S > 1:
        out['band power (1-s FFTs)'] = C * S * (fft(fs) + fs)
    if b & {'wav', 'wavt', 'wava'}:
        out['wavelet (DWT)'] = C * 40 * T
    if 'stat' in b:
        out['statistics'] = C * 20 * T
    if 'statt' in b:
        out['statistics per 1 s'] = C * 10 * T
    if b & {'coh', 'icoh', 'wpli'}:
        L = fs if T >= 2 * fs else fs // 2
        K = (T - L) // (L // 2) + 1
        nb = min(L // 2, int(50 * L / fs))
        P = C * (C - 1) // 2
        out['cross-spectra (coh / wPLI)'] = C * K * fft(L) + 8 * P * K * nb * len(b & {'coh', 'icoh', 'wpli'})
    if 'ent' in b:
        L = min(T, 2 * fs)
        K = max(1, (T - L) // (L // 2) + 1)
        out['entropy / fractal'] = C * (K * fft(L) + 60 * T)
    if b & {'slb', 'slp'}:
        out['sleep 2-s segment FFTs'] = C * (T // (2 * fs)) * (fft(2 * fs) + 2 * fs)
    if 'slb' in b:
        L = min(T, 4 * fs)
        K = max(1, (T - L) // (L // 2) + 1)
        out['sleep bands (Welch, slow-wave amplitude)'] = C * (K * fft(L) + 2 * fft(T) + T)
    if 'slp' in b:
        out['sleep physiology (filters, Hilbert, events)'] = C * (5 * 80 * T + 2 * fft(T) + 20 * T)
    if 'xdn' in gens:
        n8, F = -(-T // 8), 8
        out['xDAWN waveform (filter, projection, templates)'] = C * 80 * T + 2 * C * F * n8 + 6 * F * n8 * 4
    if set(gens) & {'ts', 'csp'}:
        f = 9 * (80 * C * T + 2 * C * C * T)
        if 'ts' in gens:
            f += 9 * 14 * C ** 3
        if 'csp' in gens:
            f += 9 * 2 * C * C * 16
        out['band covariances (ts / csp)'] = f
    return out


def classifier(m):
    nf = m['n_features']
    chain = dict(kv.split('=') for kv in m['chain'].split(';'))
    sel = nf.get('axb', nf.get('dft', nf['input']))
    f = 2 * nf['input'] + 16 * nf.get('lnt', 0)
    for q in ('lda', 'svml'):
        f += 2 * sel * nf.get(q, 0)
    if 'svmr' in nf:
        n_sv = m['n_train'] if m['n_train'] <= 8000 else 1000
        f += 2 * n_sv * sel + 2 * n_sv * nf['svmr']
    f += m['model']['trees'] * int(chain['depth'])
    if m.get('stack'):                       # second stage: n_estimators trees per class
        s2 = m['stack']['stage2']
        f += s2['n_estimators'] * m['model'].get('classes', 1) * s2['max_depth']
    return f, ('svmr' in nf)
