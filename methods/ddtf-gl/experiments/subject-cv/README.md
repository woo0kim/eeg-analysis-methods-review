# dDTF-GL, dDTF-GL+ and the feature-search sets: subject K-fold and leave one subject out

**Question.** How does the model rank when every model is trained, selected and tested on the same subject folds, cross-validated over all subjects, instead of on one fixed subject split? Subject K-fold is the repository's protocol since 2026-11-29; leave one subject out (LOSO) runs alongside. Folds, rules and tools: [tools/folds](../../../../tools/folds).

**Answer.** Under subject K-fold a dDTF-GL variant is first or level with the first on six of nine settings. The feature search's per-dataset sets are first on STEW rest vs. task (0.874, above dDTF-GL+ and LaBraM-Base, p < 0.001) and SEED (0.551, level with the shared set, p = 0.76); the shared set is second on MentalArithmetic (0.663, level with LaBraM-Base, p = 0.98); dDTF-GL is first on Mumtaz2016 (0.871, the other three variants level); dDTF-GL+ is first on SEED-V (near chance) and level with the first on STEW's 3 levels. On motor imagery dDTF-GL and dDTF-GL+ are last and the feature search's settings in the middle (BCI-IV-2a 0.50, PhysioNet-MI 0.60), below the best network (p ≤ 0.008); on Sleep-EDF-78 the best variant (the per-dataset set, κ 0.701) is sixth of twelve. dDTF-GL's and dDTF-GL+'s scores barely depend on the protocol (K-fold, LOSO and the fixed splits within ±0.06, except Mumtaz2016, where every model is lower across folds than on the fixed split); the feature search's LOSO runs are in progress.

## Results

Setting: subject K-fold as in [K-fold setting](#k-fold-setting) below (the same folds, seeds and scoring for every model). Score pooled over the folds of a seed (every sample predicted once by a model that never saw its subject), mean ± SD over seeds (K-fold: seeds 0–2, Sleep-EDF-78 seed 0, STEW seeds 0–4; LOSO: seed 0); rank among the models run on the same folds (1 = best of n); Wilcoxon p against the best model of the dataset over the (seed, fold) runs. The fixed-split score is the earlier experiment's (mean over seeds 0–4; Sleep-EDF-78 on its common test set). ᵃ fewer seeds than the protocol's (still running).

**dDTF-GL**

| Dataset | Metric | K-fold: score ± SD (rank / n) | vs. best | LOSO (rank / n) | Fixed split, earlier |
|---|---|---|---|---|---|
| BCI-IV-2a | balanced acc | 0.3427 ± 0.0029 (11 / 11) | p = 0.004 | 0.3326 (9 / 9) | 0.3276 |
| PhysioNet-MI | balanced acc | 0.3310 ± 0.0029 (11 / 11) | p < 0.001 | 0.3358 (9 / 9) | 0.3274 |
| Mumtaz2016 | balanced acc | 0.8713 ± 0.0010 (1 / 11) | best | 0.8758 (4 / 9) | 0.9192 |
| MentalArithmetic | balanced acc | 0.6169 ± 0.0089 (7 / 11) | p = 0.011 | 0.6238 (7 / 9) | 0.5833 |
| Sleep-EDF-78 | kappa | 0.5406 (12 / 12) | p = 0.002 | 0.5420 (4 / 4) | 0.5595 |
| SEED | balanced acc | 0.5190 ± 0.0006 (7 / 11) | p < 0.001 | 0.5149 (6 / 8) | 0.5237 |
| SEED-V | balanced acc | 0.2779 ± 0.0000 (2 / 9) | p = 0.030 | 0.2777 (2 / 8) | 0.2315 |
| STEW 2-class | accuracy | 0.7398 ± 0.0043 (7 / 11) | p < 0.001 | 0.7536 (6 / 9) | 0.7398 |
| STEW 3-level | accuracy | 0.5185 ± 0.0052 (7 / 9) | p < 0.001 | 0.5116 (8 / 9) | 0.5185 |

**dDTF-GL+**

| Dataset | Metric | K-fold: score ± SD (rank / n) | vs. best | LOSO (rank / n) | Fixed split, earlier |
|---|---|---|---|---|---|
| BCI-IV-2a | balanced acc | 0.3567 ± 0.0011 (10 / 11) | p = 0.004 | 0.3517 (8 / 9) | 0.3347 |
| PhysioNet-MI | balanced acc | 0.4595 ± 0.0013 (10 / 11) | p < 0.001 | 0.4628 (8 / 9) | 0.4904 |
| Mumtaz2016 | balanced acc | 0.8686 ± 0.0018 (2 / 11) | p = 0.359 | 0.8764 (3 / 9) | 0.9213 |
| MentalArithmetic | balanced acc | 0.6506 ± 0.0023 (5 / 11) | p = 0.470 | 0.6690 (2 / 9) | 0.7097 |
| Sleep-EDF-78 | kappa | 0.6757 (9 / 12) | p = 0.002 | 0.6801 (3 / 4) | 0.7207 |
| SEED | balanced acc | 0.5409 ± 0.0012 (3 / 11) | p = 0.003 | 0.5385 (2 / 8) | 0.5473 |
| SEED-V | balanced acc | 0.2866 ± 0.0019 (1 / 9) | best | 0.2834 (1 / 8) | 0.2578 |
| STEW 2-class | accuracy | 0.8191 ± 0.0024 (2 / 11) | p < 0.001 | 0.8461 (1 / 9) | 0.8191 |
| STEW 3-level | accuracy | 0.5636 ± 0.0019 (3 / 9) | p = 0.427 | 0.5565 (4 / 9) | 0.5636 |

**dDTF-GL shared set**

| Dataset | Metric | K-fold: score ± SD (rank / n) | vs. best | LOSO (rank / n) | Fixed split, earlier |
|---|---|---|---|---|---|
| BCI-IV-2a | balanced acc | 0.4996 ± 0.0012 (6 / 11) | p = 0.008 | – | 0.3738 |
| PhysioNet-MI | balanced acc | 0.5979 ± 0.0037 (4 / 11) | p = 0.003 | – | 0.6203 |
| Mumtaz2016 | balanced acc | 0.8670 ± 0.0012 (3 / 11) | p = 0.524 | – | 0.9031 |
| MentalArithmetic | balanced acc | 0.6626 ± 0.0043 (2 / 11) | p = 0.978 | – | 0.7361 |
| Sleep-EDF-78 | kappa | 0.6790 (8 / 12) | p = 0.002 | – | 0.7095 |
| SEED | balanced acc | 0.5500 ± 0.0008 (2 / 11) | p = 0.762 | – | 0.5459 |
| STEW 2-class | accuracy | 0.8149 ± 0.0027 (4 / 11) | p < 0.001 | – | 0.8149 |

**dDTF-GL per-dataset set**

| Dataset | Metric | K-fold: score ± SD (rank / n) | vs. best | LOSO (rank / n) | Fixed split, earlier |
|---|---|---|---|---|---|
| BCI-IV-2a | balanced acc | 0.5011 ± 0.0035 (5 / 11) | p = 0.008 | – | 0.5174 |
| PhysioNet-MI | balanced acc | 0.5992 ± 0.0014 (3 / 11) | p < 0.001 | – | 0.6159 |
| Mumtaz2016 | balanced acc | 0.8638 ± 0.0010 (4 / 11) | p = 0.135 | – | 0.9190 |
| MentalArithmetic | balanced acc | 0.6518 ± 0.0072 (4 / 11) | p = 0.720 | – | 0.7708 |
| Sleep-EDF-78 | kappa | 0.7011 (6 / 12) | p = 0.002 | – | 0.7306 |
| SEED | balanced acc | 0.5509 ± 0.0002 (1 / 11) | best | – | 0.5588 |
| STEW 2-class | accuracy | 0.8744 ± 0.0026 (1 / 11) | best | – | 0.8744 |

**dDTF-GL motor-imagery set**

| Dataset | Metric | K-fold: score ± SD (rank / n) | vs. best | LOSO (rank / n) | Fixed split, earlier |
|---|---|---|---|---|---|

## Setup

- **Model and recipe:** our implementation of the paper's chain (dDTF-GL) and its configuration tuned on the fixed splits' validation subjects (dDTF-GL+, [feature-tuning](../feature-tuning)), on the cached feature files; `code/protocols.py` protocols `loso` / `kfold`; and the dDTF-GL chain on the [feature search](../feature-search)'s blocks: its shared set (one configuration for every dataset) its per-dataset sets (blocks and chain chosen per dataset; none on SEED-V and STEW 3 levels) and its motor-imagery set (`wava+rtime+asym`, run on every dataset), whose runs are in that experiment's `logs/<target>/cv` (`code/fs_cv.py --protocol kfold|loso --models ...`). Each dataset's shared pipeline runs unchanged (samples, preprocessing, optimizer, epochs, checkpoint rule, metric code); only the subjects of training, validation and test change.
- **Folds** (`tools/folds/<dataset>.json`): LOSO tests one subject and validates on 20% of the others; K-fold deals the subjects into K folds (5; BCI-IV-2a 3, Sleep-EDF-78 10; STEW its existing 7, so STEW's K-fold runs are the ones of the earlier STEW experiments) and validates on 20% of the non-test subjects. Mumtaz2016 class-stratified, Sleep-EDF-78 age-stratified.
- **Selection:** the networks keep the epoch with the best validation κ (AUROC on binary tasks), as on the fixed splits; dDTF-GL has no epochs and only scores its validation part; dDTF-GL+ and the feature search's shared, per-dataset and motor-imagery sets run the configuration selected on the fixed splits' validation subjects, some of whom are test subjects in these folds (a mild advantage for them); the nested variant chooses inside each fold.
- **Hardware** (`host` of each run): ; STEW K-fold: as recorded in the earlier STEW experiments. mcl-server: 8× Quadro M6000 12 GB; mcl-server2: RTX A6000 48 GB, two runs per GPU; carc-discovery: USC CARC Discovery, V100 / P100 GPUs and CPU nodes (Slurm); dDTF-GL runs on CPU.

### K-fold setting

Every K-fold number on this page comes from this setting, the same for every model (SUMMARY.md Section 2).

| Dataset | Subjects | K | Fold 0: train / validation / test subjects | Strata | Seeds | Score |
|---|---|---|---|---|---|---|
| BCI-IV-2a | 9 | 3 | 5 / 1 / 3 | – | 0–2 | balanced accuracy |
| PhysioNet-MI | 109 | 5 | 70 / 17 / 22 | – | 0–2 | balanced accuracy |
| Mumtaz2016 | 63 | 5 | 40 / 10 / 13 | class | 0–2 | balanced accuracy |
| MentalArithmetic | 36 | 5 | 22 / 6 / 8 | – | 0–2 | balanced accuracy |
| Sleep-EDF-78 | 78 | 10 | 56 / 14 / 8 | age | 0 | κ |
| SEED | 15 | 5 | 10 / 2 / 3 | – | 0–2 | balanced accuracy |
| SEED-V | 16 | 5 | 10 / 2 / 4 | – | 0–2 | balanced accuracy |
| STEW 2-class | 48 | 7 | 34 / 7 / 7 | – | 0–4 | accuracy |
| STEW 3-level | 45 | 7 | 31 / 7 / 7 | – | 0–4 | accuracy |

- **Folds:** `tools/folds/<dataset>.json`, pinned. Every subject is a test subject in exactly one fold; in each fold 20% of the non-test subjects (pinned draw) validate and the rest train. STEW's folds are its existing 7.
- **Networks:** each dataset's shared pipeline unchanged (samples, preprocessing, recipe); the checkpoint is the epoch with the best validation κ (AUROC on the binary tasks).
- **dDTF-GL variants:** no epochs: each trains on the fold's training subjects with its configuration (table above); the validation subjects are only scored, except for the nested variant, which chooses its configuration by cross-validation over them and the training subjects.
- **Score:** the test predictions of a seed's K folds pooled into one score (every sample predicted once, by a model that never saw its subject), mean ± SD over seeds; rank among the models with a result; Wilcoxon signed-rank test (two-sided; exact for up to 50 pairs with no ties or zero differences, otherwise the normal approximation with tie correction) over the (seed, fold) runs both models have (none below 6 pairs).
- **LOSO** (where shown): the same, one subject per test fold, seed 0, tests over subjects.
- **Metric (per dataset; every model on a dataset uses the same one):** balanced accuracy (the mean recall over classes; chance = 1 / classes) on BCI-IV-2a, PhysioNet-MI, Mumtaz2016, MentalArithmetic, SEED and SEED-V, as CBraMod's benchmark reports it; Cohen's κ on Sleep-EDF-78, the sleep-staging standard, because the sleep stages are very unequal in size and κ discounts chance agreement; accuracy on STEW, as its pipeline and the dDTF-GL paper report it. Every run also has the other metrics (RESULTS.md).
- **Seeds:** "0–2" means seeds 0, 1 and 2 (each fold trained three times); "0" means seed 0 only (one run per fold). Three seeds, because K-fold already trains every model K times per seed and the folds are the main repetition; one on Sleep-EDF-78 (10 folds of up to a day each; its seed-to-seed spread on the fixed split was 0.001–0.005 κ); five on STEW, whose K-fold runs are the earlier STEW experiments' runs on the same 7 folds, made with seeds 0–4.
- **Strata:** subjects are dealt into folds so that one property is balanced across folds: Mumtaz2016 by class (each subject is a patient or a control, so every test fold has both), Sleep-EDF-78 by age (subjects of 25–101 years; sleep changes with age). "–": no stratification.

### The dDTF-GL variants

The rows above, one per variant (also in SUMMARY.md and methods/ddtf-gl/README.md).

| Variant (as in the tables) | From | Feature blocks | How the blocks are chosen | Chain after the features | Chosen on | Under subject K-fold |
|---|---|---|---|---|---|---|
| **dDTF-GL** | the paper (Cao, Li & Kuo), our implementation (methods/ddtf-gl/code/gl.py) | dDTF connectivity maps: 5 bands × C × C per window | none: the paper's | standardise → DFT selection keeps 50% → AXB → LNT projection features → XGBoost (depth 3, 500 trees, lr 0.1) | nothing is chosen | the same configuration on every dataset and fold |
| **dDTF-GL+** | feature-tuning (2026-11-20) | its 4 blocks: dDTF maps; their graph summaries (out- / in-strength, net and self flow); band power over the window; band power per 1-s segment | per dataset: the best of 6 preset combinations of the 4 blocks | tuned per dataset in three stages: projection features (LNT, LDA, linear / RBF SVM), feature counts (DFT 10–100%, AXB on / off), XGBoost (depth, trees, learning rate) | the fixed splits' validation subjects of that dataset | the fixed-split choice, run unchanged in every fold (some fixed-split validation subjects are K-fold test subjects) |
| **dDTF-GL shared set** | feature-search (2026-11-29) | from 14 (dDTF-GL+'s 4 blocks and 10 new ones: wavelet sub-band energy (wav) and per segment (wavt), the slow waveform below ~4 Hz (wava), band-power ratios (ratio), 1-s band power relative to the window (rtime), left–right asymmetry (asym), statistics (stat) and per 1-s segment (statt), coherence (coh), imaginary coherency (icoh)): wav + wava + asym + statt | one set for every dataset: greedy forward selection on the mean validation score over seven datasets | standardise → all features (no DFT selection, no AXB) → LNT → XGBoost (depth 3, 500 trees, lr 0.1) | the fixed splits' validation subjects of seven datasets | the same configuration on every dataset and fold |
| **dDTF-GL per-dataset set** | feature-search (2026-11-30): dDTF-GL+'s per-dataset tuning, extended to the 14 blocks | from the same 14; 1–3 per dataset (e.g. STEW 2-class wav + coh, SEED wav + stat, BCI-IV-2a wava + rtime + asym) | per dataset: greedy forward selection (a block is added while it raises the validation score by ≥ 0.005) | tuned per dataset in three stages: projection features (LNT, LDA, linear / RBF SVM), feature counts (DFT 10–100%, AXB on / off), XGBoost (depth, trees, learning rate) | the fixed splits' validation subjects of that dataset | the fixed-split choice, run unchanged in every fold; SEED-V and STEW 3-level: search running |
| **dDTF-GL motor-imagery set** | feature-search (2026-11-29) | wava + rtime + asym | greedy forward selection on the two motor-imagery datasets' validation scores | standardise → all features (no DFT selection, no AXB) → LNT → XGBoost (depth 3, 500 trees, lr 0.1) | the fixed splits' validation subjects of BCI-IV-2a and PhysioNet-MI | the same configuration on every dataset and fold |
| **dDTF-GL+ per dataset, nested** | feature-search, nested (2026-12-04) | from the same 14 | per dataset and per K-fold fold: the per-dataset set's greedy search and chain stages, scored by 3-fold cross-validation over the fold's own training and validation subjects | tuned per dataset in three stages: projection features (LNT, LDA, linear / RBF SVM), feature counts (DFT 10–100%, AXB on / off), XGBoost (depth, trees, learning rate), inside each fold | only the fold's non-test subjects | a configuration of its own in every fold; no test subject is used to choose |

- **Blocks (feature types):** a block is one type of feature, computed the same way for every channel, band or 1-s segment, so it gives many numbers (features) per EEG window: on BCI-IV-2a's 21 channels, band power over the window is 210 numbers, wavelet energy 378, coherence 1,050, the dDTF maps 2,205. A variant's input is its blocks joined together. The choice is made at two levels: the searches add or drop whole blocks (all of a feature type or none); inside the chain, the DFT step can then keep only the most discriminant individual numbers (dDTF-GL keeps 50%). dDTF-GL+ chooses from 4: the dDTF connectivity maps, their graph summaries, band power over the window, and band power per 1-s segment. The feature search's pool of 14 adds 10: wav (wavelet sub-band energy), wavt (wavelet energy per segment), wava (the slow waveform below ~4 Hz), ratio (band-power ratios), rtime (1-s band power relative to the window), asym (left–right asymmetry), stat (statistics: variance, skewness, kurtosis, Hjorth parameters, line length…), statt (statistics per 1-s segment), coh (coherence between channel pairs), icoh (imaginary coherency). "1–3 of 14": the per-dataset search kept one to three blocks per dataset (Mumtaz2016: graph; STEW 2-class: wav + coh; BCI-IV-2a: wava + rtime + asym).
- **Nested:** the per-dataset search (blocks from the 14, then the chain) repeated inside every K-fold fold: the configuration is chosen by 3-fold cross-validation over that fold's training and validation subjects only, then trained on the fold's training subjects and tested on its test subjects. The selection loop sits inside the evaluation loop, so no configuration is chosen with a subject it is tested on; the other tuned variants were chosen once, on the fixed splits.

## Files and reproduction

- `logs/runs/<dataset>__<loso|kfold>__fold<NNN>__<model>__s<seed>/`: `record.json` (fold, test subjects, metrics, selected epoch, host), `test.npz` (test labels, predictions, binary scores), and the run's log without progress bars (`log.txt` / `stdout.txt`), per-epoch `metrics.json` where the pipeline writes one, `fold.json` (subjects and sample counts).
- `results/results.json`: this model's rows of the collection; `results/summary.csv`: the RESULTS.md rows.

```bash
# recompute every number of every model (numpy, scipy, scikit-learn; no data, no GPU)
python tools/folds/link_stew_kfold.py /tmp/stewk          # STEW's K-fold runs live in the earlier STEW experiments
python tools/folds/collect.py --out /tmp/folds methods/*/experiments/subject-cv/logs/runs /tmp/stewk \
    methods/ddtf-gl/experiments/feature-search/logs/*/cv      # the feature search's shared and per-dataset sets
python tools/folds/summary_tables.py /tmp/folds
# re-run (GPU servers, data under $EEG_DATA_ROOT): queue a model on a dataset's folds
python methods/ddtf-gl/code/jobs.py subject-cv            # dDTF-GL's runs (CPU): code/run_jobs.sh subject-cv
python tools/folds/add_jobs.py <dataset> kfold <model> --tier 1 --seeds 0 1 2 && python tools/run_queue.py 0 1 2 3
```
