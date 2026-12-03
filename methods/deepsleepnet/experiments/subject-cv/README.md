# DeepSleepNet: subject K-fold and leave one subject out

**Question.** How does the model rank when every model is trained, selected and tested on the same subject folds, cross-validated over all subjects, instead of on one fixed subject split? Subject K-fold is the repository's protocol since 2026-11-29; leave one subject out (LOSO) runs alongside. Folds, rules and tools: [tools/folds](../../../../tools/folds).

**Answer.** Under subject K-fold braindecode's DeepSleepNet is second on Sleep-EDF-78, its own task (κ 0.747, level with L-SeqSleepNet's 0.750, p = 0.38). Off-label it is fourth on BCI-IV-2a, sixth on PhysioNet-MI and mostly in the lower half on the others.

## Results

Score pooled over the folds of a seed (every sample predicted once by a model that never saw its subject), mean ± SD over seeds (K-fold: seeds 0–2, Sleep-EDF-78 seed 0, STEW seeds 0–4; LOSO: seed 0); rank among the models run on the same folds (1 = best of n); Wilcoxon p against the best model of the dataset over the (seed, fold) runs. The fixed-split score is the earlier experiment's (mean over seeds 0–4; Sleep-EDF-78 on its common test set). ᵃ fewer seeds than the protocol's (still running).

| Dataset | Metric | K-fold: score ± SD (rank / n) | vs. best | LOSO (rank / n) | Fixed split, earlier |
|---|---|---|---|---|---|
| BCI-IV-2a | balanced acc | 0.5122 ± 0.0042 (4 / 11) | p = 0.020 | 0.5382 (1 / 9) | 0.5250 |
| PhysioNet-MI | balanced acc | 0.5905 ± 0.0054 (6 / 11) | p < 0.001 | 0.6033 (4 / 9) | 0.5877 |
| Mumtaz2016 | balanced acc | 0.7934 ± 0.0102 (10 / 11) | p = 0.015 | 0.8474 (7 / 9) | 0.8391 |
| MentalArithmetic | balanced acc | 0.6043 ± 0.0213 (10 / 11) | p < 0.001 | 0.6289 (6 / 9) | 0.5917 |
| Sleep-EDF-78 | kappa | 0.7465 (2 / 12) | p = 0.375 | – | 0.7625 |
| SEED | balanced acc | 0.5187 ± 0.0031 (8 / 11) | p < 0.001 | 0.5039 (8 / 8) | 0.5034 |
| SEED-V | balanced acc | 0.2631 ± 0.0055 (8 / 9) | p = 0.002 | 0.2644 (5 / 8) | 0.2421 |
| STEW 2-class | accuracy | 0.7168 ± 0.0100 (10 / 11) | p < 0.001 | 0.7517 (7 / 9) | 0.7168 |
| STEW 3-level | accuracy | 0.5468 ± 0.0090 (5 / 9) | p = 0.158 | 0.5297 (6 / 9) | 0.5468 |

## Setup

- **Model and recipe:** braindecode 1.8.1's `DeepSleepNet` (single-epoch), off-label outside Sleep-EDF, as in the earlier pipeline experiments. Each dataset's shared pipeline runs unchanged (samples, preprocessing, optimizer, epochs, checkpoint rule, metric code); only the subjects of training, validation and test change.
- **Folds** (`tools/folds/<dataset>.json`): LOSO tests one subject and validates on 20% of the others; K-fold deals the subjects into K folds (5; BCI-IV-2a 3, Sleep-EDF-78 10; STEW its existing 7, so STEW's K-fold runs are the ones of the earlier STEW experiments) and validates on 20% of the non-test subjects. Mumtaz2016 class-stratified, Sleep-EDF-78 age-stratified.
- **Selection:** the networks keep the epoch with the best validation κ (AUROC on binary tasks), as on the fixed splits; dDTF-GL has no epochs and only scores its validation part; dDTF-GL+ runs the configuration selected on the fixed splits' validation subjects, some of whom are test subjects in these folds (a mild advantage for it).
- **Hardware** (`host` of each run): mcl-server: BCI-IV-2a K-fold, BCI-IV-2a LOSO, PhysioNet-MI K-fold, Mumtaz2016 K-fold, Mumtaz2016 LOSO, MentalArithmetic K-fold, MentalArithmetic LOSO, STEW 2-class LOSO, STEW 3-level LOSO; mcl-server2: PhysioNet-MI LOSO, Sleep-EDF-78 K-fold, SEED K-fold, SEED LOSO, SEED-V K-fold, SEED-V LOSO; STEW K-fold: as recorded in the earlier STEW experiments. mcl-server: 8× Quadro M6000 12 GB; mcl-server2: RTX A6000 48 GB, two runs per GPU; dDTF-GL runs on CPU.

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
