# DGCNN: subject K-fold and leave one subject out

**Question.** How does the model rank when every model is trained, selected and tested on the same subject folds, cross-validated over all subjects, instead of on one fixed subject split? Subject K-fold is the repository's protocol since 2026-11-29; leave one subject out (LOSO) runs alongside. Folds, rules and tools: [tools/folds](../../../../tools/folds).

**Answer.** Under subject K-fold DGCNN loses the lead it had on Mumtaz2016 under CBraMod's fixed split (0.962 there): 0.855, fifth, level with dDTF-GL (p = 0.64); every model drops there, so that split's 11 test subjects were easy. It is the best network without pre-training on SEED and both STEW tasks, seventh on MentalArithmetic, eighth of fourteen on Sleep-EDF-78 and eleventh on both motor-imagery datasets.

## Results

Setting: subject K-fold as in [K-fold setting](#k-fold-setting) below (the same folds, seeds and scoring for every model). Score pooled over the folds of a seed (every sample predicted once by a model that never saw its subject), mean ± SD over seeds (K-fold: seeds 0–2, Sleep-EDF-78 seed 0, STEW seeds 0–4; LOSO: seed 0); rank among the models run on the same folds (1 = best of n); Wilcoxon p against the best model of the dataset over the (seed, fold) runs. The fixed-split score is the earlier experiment's (mean over seeds 0–4; Sleep-EDF-78 on its common test set). ᵃ fewer seeds than the protocol's (still running).

| Dataset | Metric | K-fold: score ± SD (rank / n) | vs. best | LOSO (rank / n) | Fixed split, earlier |
|---|---|---|---|---|---|
| BCI-IV-2a | balanced acc | 0.4135 ± 0.0071 (11 / 13) | p = 0.004 | 0.3908 (7 / 9) | 0.3458 |
| PhysioNet-MI | balanced acc | 0.4738 ± 0.0052 (11 / 13) | p < 0.001 | 0.4814 (7 / 9) | 0.4822 |
| Mumtaz2016 | balanced acc | 0.8551 ± 0.0055 (5 / 12) | p = 0.639 | 0.8738 (5 / 9) | 0.9619 |
| MentalArithmetic | balanced acc | 0.6254 ± 0.0205 (7 / 13) | p = 0.026 | 0.6690 (1 / 9) | 0.6236 |
| Sleep-EDF-78 | kappa | 0.6828 (8 / 14) | p = 0.002 | 0.6852 (5 / 9) | 0.6941 |
| SEED | balanced acc | 0.5232 ± 0.0096 (6 / 12) | p < 0.001 | 0.5323 (3 / 8) | 0.5215 |
| SEED-V | balanced acc | 0.2638 ± 0.0025 (8 / 12) | p < 0.001 | 0.2664 (4 / 8) | 0.2563 |
| STEW 2-class | accuracy | 0.7747 ± 0.0073 (6 / 12) | p < 0.001 | 0.8055 (3 / 9) | 0.7747 |
| STEW 3-level | accuracy | 0.5517 ± 0.0074 (7 / 12) | p < 0.001 | 0.5800 (2 / 9) | 0.5517 |

## Setup

- **Model and recipe:** our port of the authors' DGCNN on 5-band differential entropy, as in [cbramod-splits](../cbramod-splits) and the pipeline experiments. Each dataset's shared pipeline runs unchanged (samples, preprocessing, optimizer, epochs, checkpoint rule, metric code); only the subjects of training, validation and test change.
- **Folds** (`tools/folds/<dataset>.json`): LOSO tests one subject and validates on 20% of the others; K-fold deals the subjects into K folds (5; BCI-IV-2a 3, Sleep-EDF-78 10; STEW its existing 7, so STEW's K-fold runs are the ones of the earlier STEW experiments) and validates on 20% of the non-test subjects. Mumtaz2016 class-stratified, Sleep-EDF-78 age-stratified.
- **Selection:** the networks keep the epoch with the best validation κ (AUROC on binary tasks), as on the fixed splits; dDTF-GL has no epochs and only scores its validation part; dDTF-GL+ and the feature search's shared, per-dataset and motor-imagery sets run the configuration selected on the fixed splits' validation subjects, some of whom are test subjects in these folds (a mild advantage for them); the nested variant chooses inside each fold.
- **Hardware** (`host` of each run): mcl-server: BCI-IV-2a K-fold, BCI-IV-2a LOSO, PhysioNet-MI K-fold, Mumtaz2016 K-fold, Mumtaz2016 LOSO, MentalArithmetic K-fold, MentalArithmetic LOSO, STEW 2-class LOSO, STEW 3-level LOSO; mcl-server2: PhysioNet-MI LOSO, Sleep-EDF-78 K-fold, Sleep-EDF-78 LOSO, SEED K-fold, SEED LOSO, SEED-V K-fold, SEED-V LOSO; STEW K-fold: as recorded in the earlier STEW experiments. mcl-server: 8× Quadro M6000 12 GB; mcl-server2: RTX A6000 48 GB, two runs per GPU; carc-discovery: USC CARC Discovery, V100 / P100 GPUs and CPU nodes (Slurm); dDTF-GL runs on CPU.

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
- **Windows:** every model, dDTF-GL included, reads the same samples of a dataset: CBraMod's trials / windows at 200 Hz (BCI-IV-2a, PhysioNet-MI, Mumtaz2016, MentalArithmetic), 1-s samples (SEED, SEED-V), 30-s epochs (Sleep-EDF-78), 4-s windows (STEW; 128 Hz, the foundation models the same windows at 200 Hz). dDTF-GL's 6-s STEW windows appear only in its paper's protocol. On Sleep-EDF-78 the networks also see 20 neighbouring epochs (L-SeqSleepNet 200); the dDTF-GL variants classify each epoch alone.
- **Metric (per dataset; every model on a dataset uses the same one):** balanced accuracy (the mean recall over classes; chance = 1 / classes) on BCI-IV-2a, PhysioNet-MI, Mumtaz2016, MentalArithmetic, SEED and SEED-V, as CBraMod's benchmark reports it; Cohen's κ on Sleep-EDF-78, the sleep-staging standard, because the sleep stages are very unequal in size and κ discounts chance agreement; accuracy on STEW, as its pipeline and the dDTF-GL paper report it. Every run also has the other metrics (RESULTS.md).
- **Seeds:** "0–2" means seeds 0, 1 and 2 (each fold trained three times); "0" means seed 0 only (one run per fold). Three seeds, because K-fold already trains every model K times per seed and the folds are the main repetition; one on Sleep-EDF-78 (10 folds of up to a day each; its seed-to-seed spread on the fixed split was 0.001–0.005 κ); five on STEW, whose K-fold runs are the earlier STEW experiments' runs on the same 7 folds, made with seeds 0–4.
- **Strata:** subjects are dealt into folds so that one property is balanced across folds: Mumtaz2016 by class (each subject is a patient or a control, so every test fold has both), Sleep-EDF-78 by age (subjects of 25–101 years; sleep changes with age). "–": no stratification.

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
python tools/folds/add_jobs.py <dataset> kfold <model> --tier 1 --seeds 0 1 2 && python tools/run_queue.py 0 1 2 3
```
