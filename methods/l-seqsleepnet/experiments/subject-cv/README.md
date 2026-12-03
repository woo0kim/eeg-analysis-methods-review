# L-SeqSleepNet: subject K-fold and leave one subject out

**Question.** How does the model rank when every model is trained, selected and tested on the same subject folds, cross-validated over all subjects, instead of on one fixed subject split? Subject K-fold is the repository's protocol since 2026-11-29; leave one subject out (LOSO) runs alongside. Folds, rules and tools: [tools/folds](../../../../tools/folds).

**Answer.** Under subject K-fold L-SeqSleepNet is first on Sleep-EDF-78 (κ 0.750), level with braindecode's DeepSleepNet, LaBraM-Base, ATCNet and CBraMod (p ≥ 0.08); its Sleep-EDF-78 LOSO runs are queued on mcl-server. Off-label on STEW (30-s windows, not ranked with the 4-s models) LOSO gives 0.804 rest vs. task and 0.540 on 3 levels, against 0.767 and 0.541 under its 7 folds.

## Results

Score pooled over the folds of a seed (every sample predicted once by a model that never saw its subject), mean ± SD over seeds (K-fold: seeds 0–2, Sleep-EDF-78 seed 0, STEW seeds 0–4; LOSO: seed 0); rank among the models run on the same folds (1 = best of n); Wilcoxon p against the best model of the dataset over the (seed, fold) runs. The fixed-split score is the earlier experiment's (mean over seeds 0–4; Sleep-EDF-78 on its common test set). ᵃ fewer seeds than the protocol's (still running).

| Dataset | Metric | K-fold: score ± SD (rank / n) | vs. best | LOSO (rank / n) | Fixed split, earlier |
|---|---|---|---|---|---|
| Sleep-EDF-78 | kappa | 0.7502 (1 / 12) | best | – | 0.7725 |
| STEW 2-class | accuracy | – | – | 0.8042 | – |
| STEW 3-level | accuracy | – | – | 0.5400 | – |

## Setup

- **Model and recipe:** the released TensorFlow 1.15 code with the flags of [sleepedf78-cbramod-split](../sleepedf78-cbramod-split) (Sleep-EDF) and [stew-offlabel](../stew-offlabel) (STEW, off-label); only the file lists change. Each dataset's shared pipeline runs unchanged (samples, preprocessing, optimizer, epochs, checkpoint rule, metric code); only the subjects of training, validation and test change.
- **Folds** (`tools/folds/<dataset>.json`): LOSO tests one subject and validates on 20% of the others; K-fold deals the subjects into K folds (5; BCI-IV-2a 3, Sleep-EDF-78 10; STEW its existing 7, so STEW's K-fold runs are the ones of the earlier STEW experiments) and validates on 20% of the non-test subjects. Mumtaz2016 class-stratified, Sleep-EDF-78 age-stratified.
- **Selection:** the networks keep the epoch with the best validation κ (AUROC on binary tasks), as on the fixed splits; dDTF-GL has no epochs and only scores its validation part; dDTF-GL+ runs the configuration selected on the fixed splits' validation subjects, some of whom are test subjects in these folds (a mild advantage for it).
- **Hardware** (`host` of each run): mcl-server: Sleep-EDF-78 K-fold, STEW 2-class LOSO, STEW 3-level LOSO. mcl-server: 8× Quadro M6000 12 GB; mcl-server2: RTX A6000 48 GB, two runs per GPU; dDTF-GL runs on CPU.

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
python methods/l-seqsleepnet/experiments/subject-cv/code/add_jobs.py sleepedf kfold   # then code/export.py
python tools/folds/add_jobs.py <dataset> kfold <model> --tier 1 --seeds 0 1 2 && python tools/run_queue.py 0 1 2 3
```
