"""Inference FLOPs per sample of the dDTF-GL feature-search variants (shared, per-dataset, motor-imagery sets and the extension), counted
analytically with tools/count_flops.py's conventions (2 FLOPs per multiply-add; FFT 2.5 n log2 n; the dDTF maps as ddtf_maps(); LNT 16
per output; LDA / linear SVM 2 per selected feature and output; RBF SVM bounded above by every training sample as a support vector,
1,000 when there are more than 8,000; trees one comparison per level), from the feature blocks and the feature counts of each variant's
subject K-fold run (fold 0, seed 0; methods/ddtf-gl/experiments/feature-search/logs/<target>/cv). Only what the run computes counts:
each block's own work, with work shared between blocks (one FFT of the window for spec, ratio and asym; one of each 1-s segment for
spect, rtime and asym; one DWT for wav, wavt and wava; one set of Welch spectra for coh, icoh, wpli) counted once.

Per channel and window (C channels, T samples at fs, S = T // fs segments, L = DWT levels):
  DWT (db4, 8 taps, periodisation, both filters)  32 T      wav / wavt / wava: + 8 T (energies, kurtosis)
  window FFT 2.5 T log2 T; segment FFTs S * 2.5 fs log2 fs; band powers from them: 2 per bin
  stat 20 T, statt 10 T; ent: Welch (2-s segments) + 60 T (permutation entropy, Higuchi, Katz, Petrosian)
  Welch spectra (1-s segments, half overlap; 0.5 s below 2-s windows) K * 2.5 L log2 L per channel, cross-spectra 8 per complex
  multiply-add per pair, segment and bin up to 50 Hz (coh, icoh, wpli share them)
  fbcov, ts, csp: 9 band-pass filters (order 4, zero phase, 80 T per channel), band covariances 2 C^2 T, tangent space 14 C^3 per band
  (eigendecompositions and products), CSP 2 C^2 per filter
  ctx (Sleep-EDF-78): no new feature work (the neighbouring epochs' features are computed for those epochs anyway); hmm: negligible
  slb, slp, stk<K> (2026-12-10, the improved Sleep-EDF-78 setting ddtf-gl-pdx2 and its longer second stage ddtf-gl-pdx2L): see
  fs_flops.py; the second stage adds n_estimators x classes trees of its depth

  python tools/flops_gl.py        # prints the table and writes tools/flops_gl.json
Feeds SUMMARY.md (Section 3, "Model size and compute": the rows of the feature search's variants), next to tools/count_flops.py.
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'folds'))
FS = os.path.join(HERE, '../methods/ddtf-gl/experiments/feature-search')
sys.path.insert(0, os.path.join(FS, 'code'))
from fs_flops import PIPE, classifier, features  # noqa: E402
MODELS = ('ddtf-gl-shared', 'ddtf-gl-pd', 'ddtf-gl-mi', 'ddtf-gl-pdx', 'ddtf-gl-pdx2', 'ddtf-gl-pdx2L', 'ddtf-gl-pdx4')
STAGE1 = {'ddtf-gl-pdx2L': 'ddtf-gl-pdx2'}      # fs_stage2.py refits only the second stage (same settings): FLOPs of its first-stage run


def main():
    import summary_tables as st
    t = st.Tables(os.path.join(HERE, 'folds', 'results'))
    rows = []
    for target, pipe in PIPE.items():
        for model in MODELS:
            src = STAGE1.get(model, model)
            if model in STAGE1 and not glob.glob(os.path.join(FS, 'logs', target, 'cv', f'{target}__kfold__fold000__{model}__s0')):
                continue
            fs_ = sorted(glob.glob(os.path.join(FS, 'logs', target, 'cv', f'{target}__kfold__fold000__{src}__s0', 'metrics.json')))
            if not fs_:
                continue
            m = json.load(open(fs_[0]))
            if m.get('source'):
                pass
            blocks = m['feat'].split('+')
            gens = [g for g in (m.get('gen') or '').split(',') if g]
            feat = features(pipe, blocks, gens)
            clf, rbf = classifier(m)
            r = t.res.get((target, 'kfold', model))
            rows.append(dict(target=target, model=model, blocks=m['feat'], gen=m.get('gen') or '', chain=m['chain'],
                             features_mflops={k: v / 1e6 for k, v in feat.items()}, classifier_mflops=clf / 1e6, rbf_svm=rbf,
                             total_mflops=(sum(feat.values()) + clf) / 1e6,
                             kfold=r['pooled'][st.head(target)][0] if r and r.get('pooled') else None))
    json.dump(rows, open(os.path.join(HERE, 'flops_gl.json'), 'w'), indent=1)
    for r in rows:
        parts = ', '.join(f'{k} {v:.2f}' for k, v in sorted(r['features_mflops'].items(), key=lambda kv: -kv[1]))
        print(f"{st.SHORT[r['target']]:13} {st.MLABEL[r['model']]:36} total {r['total_mflops']:8.2f} MFLOPs | classifier "
              f"{r['classifier_mflops']:.2f}{' (RBF SVM)' if r['rbf_svm'] else ''} | {parts} | K-fold {r['kfold'] if r['kfold'] is None else round(r['kfold'], 3)}")


if __name__ == '__main__':
    main()
