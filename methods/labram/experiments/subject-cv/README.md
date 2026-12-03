# LaBraM-Base: subject K-fold and leave one subject out

**Question.** How does the model rank when every model is trained, selected and tested on the same subject folds, cross-validated over all subjects, instead of on one fixed subject split? Subject K-fold is the repository's protocol since 2026-11-29; leave one subject out (LOSO) runs alongside. Folds, rules and tools: [tools/folds](../../../../tools/folds).

**Answer.** Under subject K-fold LaBraM-Base is the steadiest network: first on MentalArithmetic and STEW's 3 levels, third on Sleep-EDF-78 and STEW rest vs. task, fourth on SEED and SEED-V, fifth on PhysioNet-MI; seventh on BCI-IV-2a and ninth on Mumtaz2016.

## Results

Score pooled over the folds of a seed (every sample predicted once by a model that never saw its subject), mean ± SD over seeds (K-fold: seeds 0–2, Sleep-EDF-78 seed 0, STEW seeds 0–4; LOSO: seed 0); rank among the models run on the same folds (1 = best of n); Wilcoxon p against the best model of the dataset over the (seed, fold) runs. The fixed-split score is the earlier experiment's (mean over seeds 0–4; Sleep-EDF-78 on its common test set). ᵃ fewer seeds than the protocol's (still running).

| Dataset | Metric | K-fold: score ± SD (rank / n) | vs. best | LOSO (rank / n) | Fixed split, earlier |
|---|---|---|---|---|---|
| BCI-IV-2a | balanced acc | 0.4950 ± 0.0081 (7 / 11) | p = 0.004 | 0.5044 (6 / 9) | 0.4477 |
| PhysioNet-MI | balanced acc | 0.5963 ± 0.0084 (5 / 11) | p < 0.001 | 0.6033 (3 / 9) | 0.6098 |
| Mumtaz2016 | balanced acc | 0.8227 ± 0.0022 (9 / 11) | p = 0.048 | 0.8652 (6 / 9) | 0.8905 |
| MentalArithmetic | balanced acc | 0.6654 ± 0.0205 (1 / 11) | best | 0.6541 (5 / 9) | 0.6562 |
| Sleep-EDF-78 | kappa | 0.7426 (3 / 12) | p = 0.322 | 0.7542 (1 / 4) | 0.7727 |
| SEED | balanced acc | 0.5371 ± 0.0041 (4 / 11) | p = 0.121 | 0.5477 (1 / 8) | 0.5822 |
| SEED-V | balanced acc | 0.2752 ± 0.0016 (4 / 9) | p = 0.035 | 0.2713 (3 / 8) | 0.2214 |
| STEW 2-class | accuracy | 0.8179 ± 0.0107 (3 / 11) | p < 0.001 | 0.8270 (2 / 9) | 0.8179 |
| STEW 3-level | accuracy | 0.5670 ± 0.0082 (1 / 9) | best | 0.5950 (1 / 9) | 0.5670 |

## Setup

- **Model and recipe:** LaBraM-Base, released code (`run_class_finetuning.py`, unmodified, through `run_labram.py`) and weights, the recipe of [finetune-cbramod-splits](../finetune-cbramod-splits); the epoch is chosen afterwards from its saved predictions, as CBraMod's monitor does (best validation κ, or AUROC on binary tasks). Each dataset's shared pipeline runs unchanged (samples, preprocessing, optimizer, epochs, checkpoint rule, metric code); only the subjects of training, validation and test change.
- **Folds** (`tools/folds/<dataset>.json`): LOSO tests one subject and validates on 20% of the others; K-fold deals the subjects into K folds (5; BCI-IV-2a 3, Sleep-EDF-78 10; STEW its existing 7, so STEW's K-fold runs are the ones of the earlier STEW experiments) and validates on 20% of the non-test subjects. Mumtaz2016 class-stratified, Sleep-EDF-78 age-stratified.
- **Selection:** the networks keep the epoch with the best validation κ (AUROC on binary tasks), as on the fixed splits; dDTF-GL has no epochs and only scores its validation part; dDTF-GL+ runs the configuration selected on the fixed splits' validation subjects, some of whom are test subjects in these folds (a mild advantage for it).
- **Hardware** (`host` of each run): mcl-server: BCI-IV-2a K-fold, BCI-IV-2a LOSO, PhysioNet-MI K-fold, Mumtaz2016 K-fold, Mumtaz2016 LOSO, MentalArithmetic K-fold, MentalArithmetic LOSO, STEW 2-class LOSO, STEW 3-level LOSO; mcl-server2: PhysioNet-MI LOSO, Sleep-EDF-78 K-fold, Sleep-EDF-78 LOSO, SEED K-fold, SEED LOSO, SEED-V K-fold, SEED-V LOSO; STEW K-fold: as recorded in the earlier STEW experiments. mcl-server: 8× Quadro M6000 12 GB; mcl-server2: RTX A6000 48 GB, two runs per GPU; dDTF-GL runs on CPU.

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
