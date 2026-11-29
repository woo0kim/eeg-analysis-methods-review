# EEGNet

> V. J. Lawhern, A. J. Solon, N. R. Waytowich, S. M. Gordon, C. P. Hung, B. J. Lance, *EEGNet: a compact
> convolutional neural network for EEG-based brain–computer interfaces*, J. Neural Eng. 15:056013, 2018.
> doi:[10.1088/1741-2552/aace8c](https://doi.org/10.1088/1741-2552/aace8c)

- Authors' code: [vlawhern/arl-eegmodels](https://github.com/vlawhern/arl-eegmodels) (Keras / TensorFlow). Not used here.
- Implementation evaluated: braindecode's `EEGNet` (named `EEGNetv4` before braindecode 1.x), in PyTorch.
  `upstream/` is a git submodule of [braindecode/braindecode](https://github.com/braindecode/braindecode) pinned at
  `85b8b5c` (release v1.8.1, 2026-08-31), installed into the experiment's environment from that directory.
  braindecode was chosen over the authors' Keras code so that EEGNet runs inside the other methods' PyTorch
  pipelines unchanged.
- License: braindecode is BSD-3-Clause. `experiments/bciciv2a-epoch-selection/code/run_eegnet.py` imports the EEG
  Conformer experiment's GPL-3.0 training loop and is GPL-3.0 as well.

EEGNet's own paper is reproduced on its SMR dataset (BCI-IV-2a) with the paper's protocols
([bciciv2a-paper-protocol](experiments/bciciv2a-paper-protocol)). Otherwise it is the baseline that two of the papers we validate compare
against: EEG Conformer (Table II) and CBraMod (Tables 3, 10, 12, 15). Each experiment runs it inside that paper's
own pipeline so that only the model differs. Both experiments in this folder use braindecode's `EEGNet`; the older
cross-subject runs inside CBraMod's experiment used our own PyTorch implementation, and
[braindecode-cbramod-splits](experiments/braindecode-cbramod-splits) repeats them with braindecode's.

## Experiments

**Protocol (since 2026-11-29): subject K-fold cross-validation**, with leave one subject out alongside: every model on the same pinned subject folds ([tools/folds](../../tools/folds)); results in [subject-cv](experiments/subject-cv) and [SUMMARY.md](../../SUMMARY.md) Section 2. The fixed-split experiments below remain for comparison.

**Scope (since 2026-11-19): subject-independent protocols only.** The subject-dependent experiments below are kept, but their numbers are no longer reported in SUMMARY.md, RESULTS.md or the reports: [bciciv2a-epoch-selection](experiments/bciciv2a-epoch-selection) (within-subject), and the SEED / SEED-V trial-split runs (every subject in training and test) of [seed-cbramod-pipeline](experiments/seed-cbramod-pipeline) and [braindecode-seed](experiments/braindecode-seed).

| Experiment | Dataset | Question | Finding |
|---|---|---|---|
| [subject-cv](experiments/subject-cv) | all 8 datasets | Every model on the same pinned subject folds of all 8 datasets: subject K-fold (the protocol since 2026-11-29) and leave one subject out | EEGNet is third on BCI-IV-2a (level with the best, EEG Conformer, p = 0.16) and third on SEED-V (near chance), and last on both STEW tasks and next to last on Sleep-EDF-78. Its first place on BCI-IV-2a under CBraMod's fixed 5 / 2 / 2 split belonged to that split's two test subjects: over three folds EEG Conformer, ATCNet and EEGNet are level. |
| [bciciv2a-paper-protocol](experiments/bciciv2a-paper-protocol) | BCI IV 2a, its paper's within- and cross-subject protocols | Does EEGNet reproduce its own paper's SMR results with the paper's preprocessing, training and splits? | Yes: across subjects 0.394 vs. about 0.40 (90 folds); within subjects 0.683 vs. about 0.68 when the four blocks are cut from both sessions (0.601 from the training session alone). The paper gives these numbers only in figures. |
| [bciciv2a-epoch-selection](experiments/bciciv2a-epoch-selection) | BCI IV 2a, within-subject | Does EEG Conformer's lead over EEGNet survive when both are trained by Conformer's released loop and their reported epoch is chosen by the same rule? | Only under the test-set maximum. Under that rule Conformer leads by 6.10 pp (78.72 vs. 72.62%, all 9 subjects, Wilcoxon p = 0.0039). At the last-100-epoch mean or the final epoch the two are level (EEGNet ahead by 0.76 and 0.14 pp). With a validation split Conformer leads by 2.65 pp (70.01 vs. 67.36%), not significantly (p = 0.16). Conformer's test accuracy fluctuates about 5× more from epoch to epoch, so the maximum inflates it more. |
| [pytorch-cbramod-splits](experiments/pytorch-cbramod-splits) | PhysioNet-MI, BCI-IV-2a, Mumtaz2016, MentalArithmetic, cross-subject | How does EEGNet do through CBraMod's released fine-tuning pipeline? | It is the best of all models on BCI-IV-2a (0.5288 balanced accuracy vs. 0.4571 for CBraMod and 0.4477 for LaBraM-Base). It ties on Mumtaz2016 and is below both foundation models on PhysioNet-MI. Our own PyTorch EEGNet-8,2; the runs were made inside CBraMod's [finetune-public-datasets](../cbramod/experiments/finetune-public-datasets) and moved here on 2026-10-29. |
| [braindecode-cbramod-splits](experiments/braindecode-cbramod-splits) | PhysioNet-MI, BCI-IV-2a, Mumtaz2016, MentalArithmetic, cross-subject | Does braindecode's `EEGNet`, through the same CBraMod pipeline, give the same numbers as our PyTorch EEGNet? | Yes: none of the 12 metrics differs significantly (closest: PhysioNet-MI, −0.012, p = 0.053). Still the best model on BCI-IV-2a (0.5255) and tied on Mumtaz2016; 8 of 12 metrics within noise of the CBraMod paper's EEGNet rows (our PyTorch EEGNet: 6). |
| [sleepedf-cbramod-pipeline](experiments/sleepedf-cbramod-pipeline) | Sleep-EDF-78 | How does our PyTorch EEGNet-8,2 do as the epoch encoder of CBraMod's sleep-staging pipeline, against every other model under the same conditions? | It is the weakest model, with braindecode's EEGNet: κ 0.681 on the common test set, with CBraMod 0.086 higher (p < 0.001). REM (F1 0.59) and N1 (0.31) are its weakest stages. Unlike on BCIC-IV-2a, where it beat both foundation models, it is no match for them here. |
| [braindecode-sleepedf](experiments/braindecode-sleepedf) | Sleep-EDF-78 | Does braindecode's `EEGNet`, in the same pipeline, give our implementation's numbers? | Yes: κ 0.6808 vs. 0.6815 (p = 0.95), balanced accuracy +0.001 (p = 0.89), no stage differs significantly, despite braindecode's max-norm constraint, Keras batch-norm defaults and Glorot initialisation. |
| [seed-cbramod-pipeline](experiments/seed-cbramod-pipeline) | SEED, SEED-V | Our EEGNet in the shared SEED pipeline | Matches its row in the CBraMod paper on SEED-V (p = 0.31); the weakest original implementation on both trial splits |
| [braindecode-seed](experiments/braindecode-seed) | SEED, SEED-V | Does braindecode's `EEGNet` match? | Yes (p = 0.093, 0.26) |
| [stew-cbramod-pipeline](experiments/stew-cbramod-pipeline) | STEW | Our EEGNet on STEW | The weakest model on both tasks (0.665 rest vs. task) |
| [braindecode-stew](experiments/braindecode-stew) | STEW | Does braindecode's `EEGNet` match? | Yes on both tasks (p = 0.31, p = 0.56) |

## Not yet covered

The EEGNet paper's P300, ERN and MRCP results (its SMR results, within and across subjects, with its own preprocessing and training
recipe, are in [bciciv2a-paper-protocol](experiments/bciciv2a-paper-protocol)); BCI IV 2b (the other EEG Conformer dataset).
