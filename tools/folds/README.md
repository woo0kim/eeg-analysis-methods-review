# Subject folds: leave-one-subject-out and subject K-fold

The fixed subject splits used so far (CBraMod's splits of its four datasets, the 62 / 8 / 8 split of Sleep-EDF-78, the 9 / 3 / 3 and
10 / 3 / 3 subject splits of SEED and SEED-V) test every model on a few subjects chosen once. This folder holds two cross-validated
replacements, pinned so that every model, network or not, is trained, selected and tested on exactly the same subjects:

| File | What it is |
|---|---|
| `inventory.json` | every dataset's subjects as the shared pipelines hold them (samples and classes per subject, the fixed split each was in, Sleep-EDF ages); written by `inventory.py` where the data are |
| `<dataset>.json` | the folds: `subjects`, `loso` (one entry per subject), `kfold` (K entries), each entry `{test, val, train}` subject lists; written by `make_folds.py` from the inventory (`--check` re-creates and compares) |
| `subjects.py` | the subject of an LMDB sample key, for every dataset |
| `fold_shim.py`, `site/sitecustomize.py` | run any LMDB pipeline on a fold without editing it (below) |
| `sleep_fold_dir.py` | a Sleep-EDF dataset directory whose `split.json` holds a fold |
| `add_jobs.py` | queue a model on a dataset's folds, with the pipeline's own command |
| `collect.py` | score every run, per fold and pooled over folds |
| `link_stew_kfold.py` | link STEW's existing 7-fold runs under `collect.py`'s run names (STEW's K-fold) |
| `export_runs.py` | copy each run's `record.json`, `test.npz` and cleaned logs into `methods/<method>/experiments/subject-cv/logs/runs/` |
| `results/` | `collect.py`'s output over the exported runs: `results.json`, `runs.json`, `results.txt` |
| `fixed_split.json` | the fixed-split scores of SUMMARY.md as of `2162f544`, for comparison |
| `summary_tables.py` | the K-fold / LOSO tables, written into SUMMARY.md's `<!-- folds:NAME -->` blocks |
| `write_method_docs.py` | each method's `subject-cv` README, `results/results.json` and `summary.csv` |
| `compare.py` | quick per-dataset tables of one or more collect outputs |
| `report/` | figures (`make_figs.py`), the 2026-11-29 report and deck (`make_report.py`, `make_deck.py`) the 2026-12-03 ones (`make_report_1203.py`, `make_deck_1203.py`) and the 2026-12-08 ones (`make_report_1208.py`, `make_deck_1208.py`); `xgb_summary.py` (in `tools/folds/`) writes `results/xgb_tuning.json`, which they read |

## The folds

| Dataset | Subjects | LOSO: train / val / test subjects | K | K-fold: train / val / test subjects (fold 0) | Strata |
|---|---|---|---|---|---|
| BCI-IV-2a | 9 | 6 / 2 / 1 | 3 | 5 / 1 / 3 | – |
| PhysioNet-MI | 109 | 86 / 22 / 1 | 5 | 70 / 17 / 22 | – |
| Mumtaz2016 | 63 (30 healthy, 33 MDD) | 49 / 13 / 1 | 5 | 40 / 10 / 13 | class (folds and validation draws) |
| MentalArithmetic | 36 | 28 / 7 / 1 | 5 | 22 / 6 / 8 | – |
| Sleep-EDF-78 | 78 | 62 / 15 / 1 | 10 | 56 / 14 / 8 | age (as the 62 / 8 / 8 split) |
| SEED | 15 | 11 / 3 / 1 | 5 | 10 / 2 / 3 | – |
| SEED-V | 16 | 12 / 3 / 1 | 5 | 10 / 2 / 4 | – |
| STEW, rest vs. task | 48 | 38 / 9 / 1 | 7 | 34 / 7 / 7 | the existing folds (below) |
| STEW, 3 rating levels | 45 | 35 / 9 / 1 | 7 | 31–33 / 6–7 / 6–7 | the existing folds |

- **Rules.** LOSO: one subject is the test set; 20% of the other subjects (rounded) are drawn at random for validation; the rest train.
  K-fold: subjects are dealt into K near-equal folds; fold k is the test set; 20% of the other subjects are drawn for validation. K = 5,
  except BCI-IV-2a (9 subjects, K = 3), Sleep-EDF-78 (K = 10, the usual choice for it in sleep staging) and STEW, whose existing 7 folds
  (`methods/cbramod/experiments/finetune-stew/results/folds.json`, from the dDTF-GL paper's GroupKFold; validation = the next fold) are
  kept, so STEW's K-fold results are the ones already in the repository. All draws come from `numpy.random.default_rng` with a seed
  per dataset, protocol and fold, and are pinned in the JSON files: nothing depends on library versions.
- **Validation** is used as each pipeline uses it: networks keep the epoch with the best validation κ (AUROC on binary tasks), as on the
  fixed splits; dDTF-GL only scores it; dDTF-GL+ runs the configuration selected on the fixed splits' validation subjects
  (`methods/ddtf-gl/experiments/feature-tuning`), without a new search.
- **Seeds.** LOSO: seed 0 (each fold is one subject; the folds are the replicates). K-fold: seeds 0–2, except Sleep-EDF-78 (seed 0;
  its seed-to-seed spread on the fixed split was 0.001–0.005 κ).

## How a pipeline is run on a fold

Nothing in a pipeline changes but its subjects:

- **LMDB pipelines** (CBraMod's four datasets, SEED, SEED-V: CBraMod's released `finetune_main.py`, our `run_eegnet.py`, `run_dgcnn.py`,
  `run_models.py`, `run_emo.py`, LaBraM's `run_labram.py` / `run_labram_seed.py`). Each reads its train / val / test key lists from the
  LMDB's `__keys__` entry. With `tools/folds/site` on `PYTHONPATH` and `FOLD_DATASET`, `FOLD_PROTOCOL`, `FOLD_INDEX` set, Python's start-up
  hook loads `fold_shim.py`, which returns the fold's key lists for that one entry (every key assigned by its subject; a key of an
  unknown subject or a subject without keys stops the run). It also makes `roc_auc_score` return NaN instead of raising on a one-class
  test set (a Mumtaz2016 LOSO subject; CBraMod's Evaluator would crash) and saves the test labels, predictions and scores of the final
  test evaluation to `eval_test.npz`, as CBraMod's Trainer does not save predictions.
- **Sleep-EDF**: the loader reads `split.json` from its dataset directory; `sleep_fold_dir.py` makes one directory per fold with the
  sequences linked and the fold's `split.json`.
- **STEW**: `finetune-stew/code/stew_data.py` takes `--folds tools/folds/STEW.json#loso`.
- **dDTF-GL**: `methods/ddtf-gl/code/protocols.py` protocols `loso` and `kfold` read the same files.

## Metrics

`collect.py` scores each run's test predictions per fold and pooled over the folds of a seed. Pooled scores are the headline: each sample
is predicted once, by a model that never saw its subject, and the score is defined even where a fold's is not (one-class LOSO subjects).

## Refreshing the results and the write-up

When runs finish on the servers (`~/repro-folds/runs`; dDTF-GL's in `~/repro-gl/runs/subject-cv` and mcl-server2's `ddtf-runs`):

```bash
# on each server, from ~/repro-folds (L-SeqSleepNet first writes test_preds.npz, in the tf115 env)
~/miniforge3/envs/tf115/bin/python repo/methods/l-seqsleepnet/experiments/subject-cv/code/export.py ~/repro-folds
python repo/tools/folds/collect.py --out collect/n1 runs          # collect/n2 on mcl-server2
# here: fetch collect/n1/runs and each raw run's small text files (log.txt, stdout.txt, metrics.json, fold.json, host.txt), then
python tools/folds/export_runs.py <fetched collect/n1> <fetched raw runs>
python tools/folds/link_stew_kfold.py /tmp/stewk
# the feature search's dDTF-GL settings run in ~/gl-feature-search/runs/<target>/cv on mcl-server (fs_cv.py --protocol kfold|loso):
# copy those run directories to methods/ddtf-gl/experiments/feature-search/logs/<target>/cv first
python tools/folds/collect.py --out tools/folds/results methods/*/experiments/subject-cv/logs/runs /tmp/stewk \
    methods/ddtf-gl/experiments/feature-search/logs/*/cv
python tools/folds/summary_tables.py tools/folds/results --write SUMMARY.md
python tools/folds/write_method_docs.py tools/folds/results
python tools/build_results_index.py
# figures, report, deck (python-docx, python-pptx, matplotlib); the deck regenerates from its own previous version
python tools/folds/report/make_figs.py . <figs>
cp <figs>/fig_rank_flops.png docs/figures/subject-cv_rank_vs_flops.png     # the figure SUMMARY.md shows (rank against FLOPs)
python tools/folds/report/make_report.py . <figs> docs/reports/subject-cv/<date>_subject-cv_weekly-report.docx
python tools/folds/report/make_deck.py . <figs> docs/reports/subject-cv/2026-11-29_subject-cv_weekly-slides.pptx \
    docs/reports/subject-cv/<date>_subject-cv_weekly-slides.pptx
# the 2026-12-03 report and deck (with the feature search's settings): make_report_1203.py <repo> <figs> <out.docx>, and
# make_deck_1203.py <repo> <figs> docs/reports/subject-cv/2026-12-03_subject-cv_weekly-slides.pptx <out.pptx> (the deck is its own base)
# from 2026-12-08 on each meeting gets a new folder docs/reports/<date>_<topic>/ and new generators; the 12/8 ones:
python tools/folds/xgb_summary.py tools/folds/results
python tools/folds/report/make_report_1208.py . <figs> docs/reports/2026-12-08_ddtf-gl-improvement/2026-12-08_ddtf-gl-improvement_weekly-report.docx
python tools/folds/report/make_deck_1208.py . <figs> docs/reports/2026-12-08_ddtf-gl-improvement/2026-12-08_ddtf-gl-improvement_weekly-slides.pptx \
    <out.pptx>                                                     # its own base, like the 12/3 deck
# the 12/10 ones (improvement rounds on Sleep-EDF-78 and BCI-IV-2a):
python tools/folds/improve_rounds.py tools/folds/results                       # results/improve_rounds.json
python tools/folds/report/make_figs_1210.py . <figs>                           # Figure A; copy fig_sleep.png to docs/figures/subject-cv_sleep_improved.png
python tools/folds/report/make_report_1210.py . <figs> docs/reports/2026-12-10_ddtf-gl-sleep-bci/2026-12-10_ddtf-gl-sleep-bci_weekly-report.docx
python tools/folds/report/make_deck_1210.py . <figs> docs/reports/2026-12-10_ddtf-gl-sleep-bci/2026-12-10_ddtf-gl-sleep-bci_weekly-slides.pptx <out.pptx>
# the final result table and figure (every method on every dataset, the improved dDTF-GL; SUMMARY.md "Final results"):
python tools/folds/final_results.py                                             # results/final_results.json, docs/figures/final_results{,_wide}.png
# the 12/11 ones (round 4 on BCI-IV-2a):
python tools/flops_gl.py                                                       # tools/flops_gl.json (FLOPs of the new settings)
python tools/folds/report/make_figs_1211.py . <figs>                           # Figure A; copy fig_bci.png to docs/figures/subject-cv_bci_improved.png
python tools/folds/report/make_report_1211.py . <figs> docs/reports/2026-12-11_ddtf-gl-bci/2026-12-11_ddtf-gl-bci_weekly-report.docx
python tools/folds/report/make_deck_1211.py . <figs> docs/reports/2026-12-11_ddtf-gl-bci/2026-12-11_ddtf-gl-bci_weekly-slides.pptx <out.pptx>
```

The prose of SUMMARY.md Section 2, the report and the deck states numbers that the scripts do not check: re-read it against the new
tables.
