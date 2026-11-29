# EEGNet on BCI-IV-2a with its own paper's protocol

**Question.** Does EEGNet reproduce its own paper's SMR (BCI Competition IV 2a) results when it is trained and evaluated exactly as the
paper describes, within and across subjects? Until now EEGNet ran here only inside other papers' pipelines (EEG Conformer's, CBraMod's).

**Answer.** Yes, once the paper's unstated choice of trials is resolved. Across subjects EEGNet-8,2 scores 0.394 (2 SE 0.028, 90 folds)
against about 0.40 in the paper's Fig. 5. Within subjects the paper does not say which trials its four blocks are cut from: blocks of
the training session alone (288 trials, the count its Table 1 lists) give 0.601, about 0.08 below the paper's 0.68; blocks of both
sessions (576 trials) give 0.683, the paper's value. EEGNet-4,2 behaves the same (0.652 vs. about 0.63 within, 0.395 vs. 0.40 across).

The within-subject numbers are subject-dependent: they are kept here as the reproduction of the paper's protocol, and are not part of the
repository's subject-independent comparisons (SUMMARY.md, scope).

## Results

Accuracy on the test trials, mean over runs; ± is 2 standard errors as in the paper's error bars (within: over the 9 subject means;
cross: over the 90 folds). The paper gives SMR results only as bar charts; its values are read off Fig. 3 and Fig. 5 (to about ±0.01).

| Protocol | EEGNet-8,2 | EEGNet-4,2 | Paper: EEGNet-8,2 / 4,2 | Runs |
|---|---|---|---|---|
| Within-subject, 4 blocks of the training session (288 trials) | 0.601 ± 0.120 | 0.586 ± 0.108 | 0.68 / 0.63 (Fig. 3) | 9 subjects × 4 folds × 3 seeds |
| Within-subject, 4 blocks of both sessions (576 trials) | **0.683 ± 0.107** | **0.652 ± 0.110** | 0.68 / 0.63 (Fig. 3) | 9 subjects × 4 folds × 3 seeds |
| Cross-subject, 5 training and 3 validation subjects, test = the held-out subject's evaluation session, 10 repeats | **0.394 ± 0.028** | **0.395 ± 0.028** | 0.40 / 0.40 (Fig. 5) | 9 subjects × 10 repeats |

Per subject (EEGNet-8,2):

| Subject | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| Within, training session | 0.659 | 0.449 | 0.784 | 0.447 | 0.433 | 0.347 | 0.723 | 0.757 | 0.814 |
| Within, both sessions | 0.733 | 0.504 | 0.870 | 0.563 | 0.519 | 0.492 | 0.830 | 0.798 | 0.840 |
| Cross-subject | 0.553 | 0.278 | 0.481 | 0.353 | 0.271 | 0.289 | 0.296 | 0.547 | 0.478 |

- **The paper's selection rule is not what makes the numbers.** At the last of the 500 epochs (no validation stopping) the scores are
  within 0.015 of the selected epoch's, and selecting on validation accuracy instead of loss changes them by at most 0.022
  (`results/results.txt`).
- **The two EEGNet sizes tie**, as the paper reports (no significant difference between EEGNet-4,2 and EEGNet-8,2).
- **Cross-subject accuracy is low for every subject but 1, 3, 8 and 9** (0.27–0.35 for subjects 2, 4, 5, 6 and 7, chance 0.25), the
  usual picture for this dataset across subjects.

## Paper vs. this reproduction

### What differs, and why

| | Paper (Lawhern et al. 2018, arXiv v4) | Here | Why |
|---|---|---|---|
| Code | the authors' Keras code (arl-eegmodels) | braindecode 1.8.1 `EEGNet` (`methods/eegnet/upstream`), PyTorch training loop in `code/run.py` | the repository's EEGNet; its batch norm (eps 1e-3, momentum 0.01), max-norm constraints (1 on the spatial filters, 0.25 on the dense layer: `final_layer_with_constraint=True`) and initialisation follow the Keras model |
| Preprocessing | "the same EEG pre-processing procedure as described in [32] (Schirrmeister et al.), using software that was provided by the authors"; 128 Hz; band-pass 4–40 Hz (Table 1) | the 22 EEG channels of the BNCI `.mat` files in µV; missing values → channel mean; causal 3rd-order Butterworth 4–40 Hz; exponential moving standardisation (factor 0.001, init block 1000); resampled to 128 Hz (polyphase); window 0.5–2.5 s after the cue (256 samples) | Schirrmeister et al.'s procedure for this dataset (braindecode's original BCI IV 2a example), with Table 1's band; see `code/prepare.py` |
| Hardware | Quadro M6000 | RTX A6000 (mcl-server2), two runs per GPU | the shared queue |

### Settings we had to choose

| Setting | Paper | Used | Why |
|---|---|---|---|
| Trials the within-subject blocks are cut from | not stated ("four-fold blockwise cross-validation, where two of the four blocks are chosen to be the training set, one block as the validation set, and the final block as testing"; Table 1: 288 trials per subject) | both readings: the training session (4 blocks of 72) and both sessions (4 blocks of 144: the halves of each session) | the paper's text allows both; the both-session reading reproduces its numbers |
| Which block validates | not stated | fold k: test block k, validation block k + 1 (mod 4), training the other two | the simplest rotation |
| Batch size | not stated | 16 | the authors' example script (arl-eegmodels `examples/ERP.py`) |
| Adam settings | "default parameters" | lr 0.001, betas 0.9 / 0.999, eps 1e-7 | Keras' defaults |
| Cross-subject subject draws | "at random", 10 repeats | `numpy.random.default_rng([20261124, subject, repeat])`; the model seed is the repeat number | pinned |
| Seeds, within-subject | not stated | 3 per subject (0–2) | spread over initialisation |
| Trial rejection | none mentioned | none (all 288 trials per session) | |
| Order of resampling and filtering | not stated | filter and standardise at 250 Hz, then resample | Schirrmeister et al. process at the original rate |

### Run configuration

EEGNet-F1,D with F2 = F1 · D, temporal kernel 32 samples (the paper's SMR setting), depthwise kernel 16, pooling 4 and 8, dropout 0.5
within-subject and 0.25 cross-subject, categorical cross-entropy, Adam (lr 0.001), batch 16, 500 epochs, the weights of the epoch with the
lowest validation loss (Keras' `ModelCheckpoint(save_best_only=True)`), no class weights. Software: PyTorch 2.1.2 (CUDA 11.8), braindecode
1.8.1 from the pinned submodule, NumPy 1.26.4, SciPy 1.17.1 (`env/pip_freeze.txt`, conda env `bd-labram`). Hardware: mcl-server2, NVIDIA
RTX A6000, two runs per GPU; a cross-subject job (10 repeats) took about 25–80 minutes, a within-subject job (4 folds) a few minutes.
The 252 runs were made on 2026-11-24.

## Files and reproduction

- `code/prepare.py` – BCI-IV-2a `.mat` files → `smr128.npz` (the paper's preprocessing)
- `code/run.py` – one job: a subject's 4 within-subject folds (`--protocol within` or `within-both`, one seed) or its 10 cross-subject
  repeats (`--protocol cross`); writes `<tag>.json` (selected epoch, test accuracy and predictions per fold) and `<tag>_curves.npz` (every
  epoch's training loss, validation loss and accuracy, test accuracy)
- `code/add_jobs.py` – queues all runs for `tools/run_queue.py`; `code/analyze.py` – `results/results.txt`, `results/results.json`;
  `code/export_summary.py` – `results/summary.csv`
- `logs/runs/` – every run's JSON and curves; `logs/stdout/` – the runs' console output

```bash
# recompute every number (numpy only)
python code/analyze.py logs/runs results_rerun && diff results_rerun/results.txt results/results.txt
# re-run (GPU, the data under $EEG_DATA_ROOT/bciciv2a/data_mat)
python code/prepare.py $EEG_DATA_ROOT/bciciv2a/data_mat smr128.npz
python code/add_jobs.py smr128.npz <work dir> <queue dir> && RUN_QUEUE_DIR=<queue dir> python ../../../../tools/run_queue.py 0 1
```
