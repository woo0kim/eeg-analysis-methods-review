# EEG Conformer

> Y. Song, Q. Zheng, B. Liu, X. Gao, *EEG Conformer: Convolutional Transformer for EEG Decoding and
> Visualization*, IEEE TNSRE 31:710–719, 2023. doi:[10.1109/TNSRE.2022.3230250](https://doi.org/10.1109/TNSRE.2022.3230250)

- Released code: [eeyhsong/EEG-Conformer](https://github.com/eeyhsong/EEG-Conformer), mirrored in
  [woo0kim/EEG-Conformer](https://github.com/woo0kim/EEG-Conformer)
- `upstream/`: git submodule pinned at `9ae149b` (2024-07-24), the code that was evaluated
- License of the released code: GPL-3.0. `experiments/*/code/run_validation.py` copies parts of
  `conformer.py` and is GPL-3.0 as well.

## Experiments

**Protocol (since 2026-11-29): subject K-fold cross-validation**, with leave one subject out alongside: every model on the same pinned subject folds ([tools/folds](../../tools/folds)); results in [subject-cv](experiments/subject-cv) and [SUMMARY.md](../../SUMMARY.md) Section 2. The fixed-split experiments below remain for comparison.

**Scope (since 2026-11-19): subject-independent protocols only.** The subject-dependent experiments below are kept, but their numbers are no longer reported in SUMMARY.md, RESULTS.md or the reports: [bciciv2a-epoch-selection](experiments/bciciv2a-epoch-selection) and [braindecode-bciciv2a](experiments/braindecode-bciciv2a) (within-subject, the paper's protocol), [seed-5fold](experiments/seed-5fold) (within-subject), and the SEED / SEED-V trial-split runs (every subject in training and test) of [seed-cbramod-pipeline](experiments/seed-cbramod-pipeline) and [braindecode-seed](experiments/braindecode-seed). Its subject-independent results are the shared pipelines' cross-subject splits, including [cbramod-splits](experiments/cbramod-splits).

| Experiment | Dataset | Question | Finding |
|---|---|---|---|
| [subject-cv](experiments/subject-cv) | all 8 datasets | Every model on the same pinned subject folds of all 8 datasets: subject K-fold (the protocol since 2026-11-29) and leave one subject out | EEG Conformer is first on BCI-IV-2a (0.550; ATCNet and EEGNet level, p ≥ 0.16), and in the lower half everywhere else: last on Mumtaz2016, sixth to eighth on PhysioNet-MI, MentalArithmetic, Sleep-EDF-78, SEED and both STEW tasks. |
| [bciciv2a-epoch-selection](experiments/bciciv2a-epoch-selection) | BCI IV 2a | How much of the reported accuracy comes from picking the best of 2000 test-set evaluations? | The released rule reproduces the paper (78.72% vs. 78.66%), but a held-out validation split gives 70.01% and the last-100-epoch mean 68.77%. |
| [braindecode-bciciv2a](experiments/braindecode-bciciv2a) | BCI IV 2a | Does braindecode's `EEGConformer` (braindecode 1.8.1), trained by the same released loop, reproduce the released model? | Yes. Its layers match the released model's, but its attention divides by √(head dim) = 2 instead of √40; with 27 runs per protocol that changes nothing measurable: 78.56% under the released rule, 69.32% with a validation split, 67.96% at the last-100-epoch mean (all p ≥ 0.07 against the released model). Its lead over EEGNet is again significant only under the released rule. |
| [sleepedf-cbramod-pipeline](experiments/sleepedf-cbramod-pipeline) | Sleep-EDF-78 | How does the released EEG Conformer do as the epoch encoder of CBraMod's sleep-staging pipeline, against every other model under the same conditions? | Among the original implementations it is second to last: κ 0.688 on the common test set, 0.080 below CBraMod (p < 0.001). It has the lowest balanced accuracy (0.645) and N3 F1 (0.56) of all models, and with braindecode's EEG Conformer the largest gain from test-set epoch selection (+0.034 κ; braindecode +0.037). Its paper has no sleep data. |
| [braindecode-sleepedf](experiments/braindecode-sleepedf) | Sleep-EDF-78 | Does braindecode's `EEGConformer`, in the same pipeline, give the released model's numbers? | Within noise overall: κ 0.701 vs. 0.688 (p = 0.47), balanced accuracy +0.035 (p = 0.089). Its N3 F1 is higher (0.71 vs. 0.56, p = 0.047); its attention scaling and larger micro-batch (batch norm over 32 sequences instead of 4) both differ, and the runs do not separate them. Both implementations stay 0.07–0.08 κ below CBraMod. |
| [seed-5fold](experiments/seed-5fold) | SEED | Does the released `conformer_seed_1s_5fold.py` reproduce 95.30%, and what does its split measure? | Yes, 98.24% (best epoch). Its folds sit inside clips: holding out whole clips drops the final epoch from 96.8% to 71.6% (p = 0.0001) |
| [seed-cbramod-pipeline](experiments/seed-cbramod-pipeline) | SEED, SEED-V | The released SEED model in the shared pipeline | On SEED-V 0.033 below its number in the CBraMod paper (p = 0.003); behind DGCNN and the foundation models on both datasets |
| [braindecode-seed](experiments/braindecode-seed) | SEED, SEED-V | Does braindecode's `EEGConformer` match? | Slightly lower (−0.010, p = 0.10; −0.024, p = 0.019) |
| [stew-cbramod-pipeline](experiments/stew-cbramod-pipeline) | STEW | The released model on STEW | 0.736 on rest vs. task, behind DGCNN and the foundation models |
| [braindecode-stew](experiments/braindecode-stew) | STEW | Does braindecode's `EEGConformer` match? | On rest vs. task (−0.004, p = 0.65); 0.022 lower on 3 levels (p = 0.018), as on SEED-V |
| [cbramod-splits](experiments/cbramod-splits) | BCI-IV-2a, PhysioNet-MI, Mumtaz2016, MentalArithmetic | The released model, and braindecode's, across subjects in CBraMod's pipeline; do the CBraMod paper's EEG Conformer rows reproduce? | Not in either direction: above the paper on BCI-IV-2a (0.504 vs. 0.470, p = 0.003), below it on the other three (−0.026 to −0.137, p ≤ 0.014). Level with EEGNet on BCI-IV-2a and above both foundation models there; in the bottom three elsewhere. braindecode's model is within noise of the released one (p ≥ 0.35). |

Its EEGNet baseline (Table II) was re-run through the same training loop and epoch-selection rules in
[methods/eegnet/experiments/bciciv2a-epoch-selection](../eegnet/experiments/bciciv2a-epoch-selection). Conformer's
lead is significant only under the released rule: +6.10 pp (p = 0.0039, Wilcoxon over 9 subjects). At the
last-100-epoch mean the two are level (−0.76 pp), and with a validation split Conformer leads by +2.65 pp
(p = 0.16).

## Not yet covered

The paper also reports BCI IV 2b (`upstream/conformer_BCIIV2b.py`).
