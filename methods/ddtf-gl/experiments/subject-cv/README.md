# dDTF-GL, dDTF-GL+ and the feature-search sets: subject K-fold and leave one subject out

**Question.** How does the model rank when every model is trained, selected and tested on the same subject folds, cross-validated over all subjects, instead of on one fixed subject split? Subject K-fold is the repository's protocol since 2026-11-29; leave one subject out (LOSO) runs alongside. Folds, rules and tools: [tools/folds](../../../../tools/folds).

**Answer.** Under subject K-fold a dDTF-GL variant is first or level with the first on six of nine settings. The feature search's per-dataset sets are first on STEW rest vs. task (0.874, above dDTF-GL+ and LaBraM-Base, p < 0.001) and SEED (0.551, level with the shared set, p = 0.76); the shared set is second on MentalArithmetic (0.663, level with LaBraM-Base, p = 0.98); dDTF-GL is first on Mumtaz2016 (0.871, the other three variants level); dDTF-GL+ is first on SEED-V (near chance) and level with the first on STEW's 3 levels. On motor imagery dDTF-GL and dDTF-GL+ are last and the feature search's settings in the middle (BCI-IV-2a 0.50, PhysioNet-MI 0.60), below the best network (p ≤ 0.008); on Sleep-EDF-78 the best variant (the per-dataset set, κ 0.701) is sixth of twelve. dDTF-GL's and dDTF-GL+'s scores barely depend on the protocol (K-fold, LOSO and the fixed splits within ±0.06, except Mumtaz2016, where every model is lower across folds than on the fixed split); the feature search's LOSO runs are in progress.

## Results

Score pooled over the folds of a seed (every sample predicted once by a model that never saw its subject), mean ± SD over seeds (K-fold: seeds 0–2, Sleep-EDF-78 seed 0, STEW seeds 0–4; LOSO: seed 0); rank among the models run on the same folds (1 = best of n); Wilcoxon p against the best model of the dataset over the (seed, fold) runs. The fixed-split score is the earlier experiment's (mean over seeds 0–4; Sleep-EDF-78 on its common test set). ᵃ fewer seeds than the protocol's (still running).

**dDTF-GL**

| Dataset | Metric | K-fold: score ± SD (rank / n) | vs. best | LOSO (rank / n) | Fixed split, earlier |
|---|---|---|---|---|---|
| BCI-IV-2a | balanced acc | 0.3427 ± 0.0029 (11 / 11) | p = 0.004 | 0.3326 (9 / 9) | 0.3276 |
| PhysioNet-MI | balanced acc | 0.3310 ± 0.0029 (11 / 11) | p < 0.001 | 0.3358 (9 / 9) | 0.3274 |
| Mumtaz2016 | balanced acc | 0.8713 ± 0.0010 (1 / 11) | best | 0.8758 (4 / 9) | 0.9192 |
| MentalArithmetic | balanced acc | 0.6169 ± 0.0089 (7 / 11) | p = 0.008 | 0.6238 (7 / 9) | 0.5833 |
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
| STEW 3-level | accuracy | 0.5636 ± 0.0019 (3 / 9) | p = 0.441 | 0.5565 (4 / 9) | 0.5636 |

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

## Setup

- **Model and recipe:** our implementation of the paper's chain (dDTF-GL) and its configuration tuned on the fixed splits' validation subjects (dDTF-GL+, [feature-tuning](../feature-tuning)), on the cached feature files; `code/protocols.py` protocols `loso` / `kfold`; and the dDTF-GL chain on the [feature search](../feature-search)'s blocks: its shared set (one configuration for every dataset) and its per-dataset sets (blocks and chain chosen per dataset; none on SEED-V and STEW 3 levels), whose runs are in that experiment's `logs/<target>/cv` (`code/fs_cv.py --protocol kfold|loso`). Each dataset's shared pipeline runs unchanged (samples, preprocessing, optimizer, epochs, checkpoint rule, metric code); only the subjects of training, validation and test change.
- **Folds** (`tools/folds/<dataset>.json`): LOSO tests one subject and validates on 20% of the others; K-fold deals the subjects into K folds (5; BCI-IV-2a 3, Sleep-EDF-78 10; STEW its existing 7, so STEW's K-fold runs are the ones of the earlier STEW experiments) and validates on 20% of the non-test subjects. Mumtaz2016 class-stratified, Sleep-EDF-78 age-stratified.
- **Selection:** the networks keep the epoch with the best validation κ (AUROC on binary tasks), as on the fixed splits; dDTF-GL has no epochs and only scores its validation part; dDTF-GL+ runs the configuration selected on the fixed splits' validation subjects, some of whom are test subjects in these folds (a mild advantage for it).
- **Hardware** (`host` of each run): ; STEW K-fold: as recorded in the earlier STEW experiments. mcl-server: 8× Quadro M6000 12 GB; mcl-server2: RTX A6000 48 GB, two runs per GPU; dDTF-GL runs on CPU.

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
