# Docs

```
docs/
├── adding-an-experiment.md          conventions for new methods and experiments
├── literature/                      literature investigations backing the reports (quotes, pages, links)
├── reports/<method>/                weekly reports and slides, one folder per method
│   └── YYYY-MM-DD_<method>_weekly-report.docx | _weekly-slides.pptx
├── reports/sleepedf/                the Sleep-EDF report, which covers every method on one dataset
├── reports/seed-stew/               the SEED, SEED-V and STEW report (every method), with DGCNN added
├── reports/review-paper/            the review-paper report: every method by dataset, patterns, target venues
├── reports/subject-cv/              every model under subject K-fold and LOSO (the protocol since 2026-11-29)
├── reports/YYYY-MM-DD_<topic>/       from 2026-12-08 on, one folder per meeting (earlier reports are left as they are)
└── templates/                       blank weekly report template
```

File names start with the report date so they sort chronologically and stay identifiable when
downloaded on their own. The experiment folders hold the code and numbers; the reports are the
narrative that went to the weekly meeting.

## Reports

| Date | Method | Report | Slides | Experiments it covers |
|---|---|---|---|---|
| 2026-09-24 | EEG Conformer | [report](reports/eeg-conformer/2026-09-24_eeg-conformer_weekly-report.docx) | [slides](reports/eeg-conformer/2026-09-24_eeg-conformer_weekly-slides.pptx) | [bciciv2a-epoch-selection](../methods/eeg-conformer/experiments/bciciv2a-epoch-selection) |
| 2026-10-01 | CBraMod | [report](reports/cbramod/2026-10-01_cbramod_weekly-report.docx) | [slides](reports/cbramod/2026-10-01_cbramod_weekly-slides.pptx) | [finetune-public-datasets](../methods/cbramod/experiments/finetune-public-datasets), [LaBraM baseline](../methods/labram/experiments/finetune-cbramod-splits) |
| 2026-10-08 | LaBraM | [report](reports/labram/2026-10-08_labram_weekly-report.docx) | [slides](reports/labram/2026-10-08_labram_weekly-slides.pptx) | [finetune-cbramod-splits](../methods/labram/experiments/finetune-cbramod-splits), [review papers: reproduction vs. citation](literature/review-papers-reproduction-vs-citation.md) |
| 2026-10-22 | ATCNet; braindecode re-implementations of all methods | [report](reports/atcnet/2026-10-22_atcnet_weekly-report.docx) | [slides](reports/atcnet/2026-10-22_atcnet_weekly-slides.pptx) | [atcnet/bciciv2a-model-selection](../methods/atcnet/experiments/bciciv2a-model-selection), [atcnet/braindecode-bciciv2a](../methods/atcnet/experiments/braindecode-bciciv2a), [eeg-conformer/braindecode-bciciv2a](../methods/eeg-conformer/experiments/braindecode-bciciv2a), [cbramod/braindecode-public-datasets](../methods/cbramod/experiments/braindecode-public-datasets), [labram/braindecode-cbramod-splits](../methods/labram/experiments/braindecode-cbramod-splits), [eegnet/braindecode-cbramod-splits](../methods/eegnet/experiments/braindecode-cbramod-splits) |
| 2026-11-01 | Sleep-EDF: all seven methods; DeepSleepNet and L-SeqSleepNet added | [report](reports/sleepedf/2026-11-01_sleepedf_weekly-report.docx) | [slides](reports/sleepedf/2026-11-01_sleepedf_weekly-slides.pptx) | [cbramod/finetune-sleepedf](../methods/cbramod/experiments/finetune-sleepedf) (shared pipeline and common test set) and the `sleepedf-cbramod-pipeline` / `braindecode-sleepedf` experiments of each method; [deepsleepnet/sleepedf20-20fold](../methods/deepsleepnet/experiments/sleepedf20-20fold), [deepsleepnet/sleepedf78-cbramod-split](../methods/deepsleepnet/experiments/sleepedf78-cbramod-split), [l-seqsleepnet/sleepedf20-loso](../methods/l-seqsleepnet/experiments/sleepedf20-loso), [l-seqsleepnet/sleepedf78-cbramod-split](../methods/l-seqsleepnet/experiments/sleepedf78-cbramod-split) |
| 2026-11-08 | SEED, SEED-V and STEW: all methods; DGCNN added and run on every dataset | [report](reports/seed-stew/2026-11-08_seed-stew_weekly-report.docx) | [slides](reports/seed-stew/2026-11-08_seed-stew_weekly-slides.pptx) | [cbramod/finetune-seed](../methods/cbramod/experiments/finetune-seed) and [cbramod/finetune-stew](../methods/cbramod/experiments/finetune-stew) (shared pipelines) and the `seed-cbramod-pipeline`, `stew-cbramod-pipeline`, `braindecode-seed` and `braindecode-stew` experiments of each method; [dgcnn/seed-paper-protocol](../methods/dgcnn/experiments/seed-paper-protocol), [eeg-conformer/seed-5fold](../methods/eeg-conformer/experiments/seed-5fold), [dgcnn](../methods/dgcnn) (all its experiments), [l-seqsleepnet/seed-offlabel](../methods/l-seqsleepnet/experiments/seed-offlabel), [l-seqsleepnet/stew-offlabel](../methods/l-seqsleepnet/experiments/stew-offlabel) |
| 2026-11-17 | Review paper: every method by dataset, patterns by characteristic, target venues | [report](reports/review-paper/2026-11-17_review-paper_weekly-report.docx) | [slides](reports/review-paper/2026-11-17_review-paper_weekly-slides.pptx) | no new runs: [SUMMARY.md](../SUMMARY.md) Section 3 (Results by method; Patterns across datasets), [tools/compare_methods.py](../tools/compare_methods.py) and the other `compare_*` scripts, [literature/review-papers-reproduction-vs-citation.md](literature/review-papers-reproduction-vs-citation.md) |
| 2026-11-20 | Review paper: subject-independent scope, every model on every dataset, dDTF-GL+ (feature tuning), FLOPs | [report](reports/review-paper/2026-11-20_review-paper_weekly-report.docx) | [slides](reports/review-paper/2026-11-20_review-paper_weekly-slides.pptx) | [ddtf-gl/feature-tuning](../methods/ddtf-gl/experiments/feature-tuning) and its final runs in the dDTF-GL pipeline experiments; [eeg-conformer/cbramod-splits](../methods/eeg-conformer/experiments/cbramod-splits), [atcnet/braindecode-cbramod-splits](../methods/atcnet/experiments/braindecode-cbramod-splits), [deepsleepnet/braindecode-cbramod-splits](../methods/deepsleepnet/experiments/braindecode-cbramod-splits), [cbramod/finetune-seed](../methods/cbramod/experiments/finetune-seed) (scratch, subject split); [tools/count_flops.py](../tools/count_flops.py); [SUMMARY.md](../SUMMARY.md) Sections 3 and 5 |
| 2026-11-29 | dDTF-GL feature search: motor imagery and one shared representation | [report](reports/ddtf-gl/2026-11-29_ddtf-gl_weekly-report.docx) | [slides](reports/ddtf-gl/2026-11-29_ddtf-gl_weekly-slides.pptx) | [ddtf-gl/feature-search](../methods/ddtf-gl/experiments/feature-search) (the search, its runs, the rank grid and Figures A–C); dDTF-GL and dDTF-GL+ from [ddtf-gl/feature-tuning](../methods/ddtf-gl/experiments/feature-tuning) and its final runs |
| 2026-11-29 | Subject K-fold for every model (now the protocol), LOSO, dDTF-GL under each protocol, each method in its paper's protocol | [report](reports/subject-cv/2026-11-29_subject-cv_weekly-report.docx) | [slides](reports/subject-cv/2026-11-29_subject-cv_weekly-slides.pptx) | [tools/folds](../tools/folds) (folds, fold injection, collection, tables) and the `subject-cv` experiment of every method ([atcnet](../methods/atcnet/experiments/subject-cv), [cbramod](../methods/cbramod/experiments/subject-cv), [ddtf-gl](../methods/ddtf-gl/experiments/subject-cv), [deepsleepnet](../methods/deepsleepnet/experiments/subject-cv), [dgcnn](../methods/dgcnn/experiments/subject-cv), [eeg-conformer](../methods/eeg-conformer/experiments/subject-cv), [eegnet](../methods/eegnet/experiments/subject-cv), [l-seqsleepnet](../methods/l-seqsleepnet/experiments/subject-cv), [labram](../methods/labram/experiments/subject-cv)); [eegnet/bciciv2a-paper-protocol](../methods/eegnet/experiments/bciciv2a-paper-protocol); [SUMMARY.md](../SUMMARY.md) Section 2 |
| 2026-12-03 | Subject K-fold complete; the dDTF-GL feature-search settings (shared and per-dataset sets) ranked with every model; LOSO status (ATCNet on USC CARC) | [report](reports/subject-cv/2026-12-03_subject-cv_weekly-report.docx) | [slides](reports/subject-cv/2026-12-03_subject-cv_weekly-slides.pptx) | the `subject-cv` experiment of every method and [ddtf-gl/feature-search](../methods/ddtf-gl/experiments/feature-search) (its K-fold runs in `logs/<target>/cv`); [tools/folds](../tools/folds); [SUMMARY.md](../SUMMARY.md) Section 2 |
| 2026-11-30 | dDTF-GL: feature blocks and chain chosen per dataset | [report](reports/ddtf-gl/2026-11-30_ddtf-gl_weekly-report.docx) | [slides](reports/ddtf-gl/2026-11-30_ddtf-gl_weekly-slides.pptx) | [ddtf-gl/feature-search](../methods/ddtf-gl/experiments/feature-search) (the per-dataset search `code/fs_perds.py`, its runs in `logs/`, `results/perds_<target>.json`, the rank grid and figures); dDTF-GL+ from [ddtf-gl/feature-tuning](../methods/ddtf-gl/experiments/feature-tuning) |
| 2026-12-08 | dDTF-GL where it trails: the per-dataset set extended, XGBoost tuning, FLOPs per sample, the best setting per dataset with every method, the feature pool; nested search and LOSO status | [report](reports/2026-12-08_ddtf-gl-improvement/2026-12-08_ddtf-gl-improvement_weekly-report.docx) | [slides](reports/2026-12-08_ddtf-gl-improvement/2026-12-08_ddtf-gl-improvement_weekly-slides.pptx) | [ddtf-gl/feature-search](../methods/ddtf-gl/experiments/feature-search) (`code/fs_improve.py`, `code/fs_xgb.py`, their runs in `logs/<target>/cv` and `logs/<target>/xgbtune`, `results/xgbtune`); [tools/folds](../tools/folds) (`pdx_ablation.py`, `xgb_summary.py`, `summary_tables.py`); [tools/count_flops.py](../tools/count_flops.py), [tools/flops_gl.py](../tools/flops_gl.py); [SUMMARY.md](../SUMMARY.md) Section 2 |
| 2026-12-10 | dDTF-GL where it trailed: Sleep-EDF-78 from fifth to first (sleep bands, scoring-rule features, a second stage over the 20-epoch sequence); BCI-IV-2a unchanged after two rounds (new features, the networks' mechanisms) | [report](reports/2026-12-10_ddtf-gl-sleep-bci/2026-12-10_ddtf-gl-sleep-bci_weekly-report.docx) | [slides](reports/2026-12-10_ddtf-gl-sleep-bci/2026-12-10_ddtf-gl-sleep-bci_weekly-slides.pptx) | [ddtf-gl/feature-search](../methods/ddtf-gl/experiments/feature-search) (`code/fs_improve2.py`, `code/fs_stage2.py`, `code/fs_features.py`, runs in `logs/<target>/improve2`, `improve3`, results in `results/improve2`, `improve3`, `improve2L`); [tools/folds](../tools/folds) (`improve_rounds.py`, `improve2_summary.py`); [SUMMARY.md](../SUMMARY.md) Section 2 |
| 2026-12-11 | dDTF-GL on BCI-IV-2a: round 4 (xDAWN time-locked waveform) takes it from fifth to third on the networks' training data (mirrored training trials, an augmentation, reported apart); compute of the new BCI-IV-2a and Sleep-EDF-78 settings | [report](reports/2026-12-11_ddtf-gl-bci/2026-12-11_ddtf-gl-bci_weekly-report.docx) | [slides](reports/2026-12-11_ddtf-gl-bci/2026-12-11_ddtf-gl-bci_weekly-slides.pptx) | [ddtf-gl/feature-search](../methods/ddtf-gl/experiments/feature-search) (`code/fs_improve2.py --round 4`, `code/fs_features.py` `erp` / `--mirror`, `code/fs_gen.py` `xdn`, runs in `logs/BCIC-IV-2a/improve4`, results in `results/improve4`); [gl_plus.py](../methods/ddtf-gl/code/gl_plus.py) (`clf=lda`); [tools/folds](../tools/folds) (`improve_rounds.py`); [tools/flops_gl.py](../tools/flops_gl.py); [SUMMARY.md](../SUMMARY.md) Section 2 |

Notes on how the reports relate to the committed code:

- **EEG Conformer, 2026-09-24.** The report also covers a third protocol (training on scrambled labels,
  subjects 1–6) that was later removed from the code (`f7f0412` in woo0kim/EEG-Conformer), so its
  numbers are not in this repository.
- **CBraMod, 2026-10-01.** Revised on 2026-10-04 after LaBraM-Base, the paper's strongest baseline, was
  re-run under CBraMod's splits, seeds and scoring ([methods/labram](../methods/labram)). Report: a new
  section 3 (CBraMod vs. LaBraM-Base, both run on our end), a "LaBraM-Base: paper / mine" column in the
  main table, one more task bullet in section I, and the sentences and conclusion that relied on the
  paper's LaBraM numbers. Slides: a new slide 4 with the same comparison, and the slide-2 takeaway. The
  "Plan for next week" section was left as written.
- **LaBraM, 2026-10-08.** No new training: the numbers come from the 20 committed runs of
  [finetune-cbramod-splits](../methods/labram/experiments/finetune-cbramod-splits) (2026-10-04), plus
  `code/selection_analysis.py` and `code/make_figure.py`, which recompute them from the saved predictions. The
  TUAB/TUEV re-runs it quotes are from two published benchmarks (EEG-FM-Bench, AdaBrain-Bench), not ours. Section
  III.6 and slides 5–6 summarize [literature/review-papers-reproduction-vs-citation.md](literature/review-papers-reproduction-vs-citation.md).
  Both files were generated from the CBraMod report and deck as templates.
- **ATCNet and braindecode, 2026-10-22.** Covers the braindecode re-runs of the four earlier methods and the new
  ATCNet experiments; every number is in the experiment READMEs above. The report fills
  `templates/weekly-report-template.docx`; the deck reuses the title, closing slide and layout of the LaBraM deck
  (there is no blank slide template).
- **Sleep-EDF, 2026-11-01.** SEED was the requested dataset, but it is license-gated and not yet available, so the
  week went to Sleep-EDF Expanded, a public dataset on which all seven methods can run (the two sleep models only
  do sleep staging). Every number comes from the committed
  `results.json` files through `tools/compare_sleepedf.py` (common test set, pairwise tests, figure). The report and
  deck were generated from the ATCNet report and deck (2026-10-22) as templates.
- **SEED, SEED-V and STEW, 2026-11-08.** Written from the results available on Sunday afternoon, 2026-11-08, and revised
  on 2026-11-09 with ATCNet's SEED / SEED-V subject-split runs, which finished after the meeting, and with the DGCNN authors'
  own TensorFlow code, run unmodified once approved (section I says so). Every number comes from the committed
  `results.json` files through `tools/compare_seed.py`, `tools/compare_stew.py` and `tools/fig_seed_stew.py`. The report
  and deck were generated from the Sleep-EDF report and deck (2026-11-01) as templates. SEED and SEED-V are
  license-gated: neither file contains data from them, only results.
- **Review paper, 2026-11-17.** No new training. Every number comes from SUMMARY.md Section 3, which comes from
  `tools/compare_methods.py` (its DGCNN table was added that week), `compare_seed.py`, `compare_stew.py` and
  `compare_sleepedf.py`. Two tests in the "best model per setting" slide and the pre-training paragraph (LaBraM-Base against
  DeepSleepNet on SEED-V's trial split, p = 0.026; against CBraMod on STEW's 3 levels, p = 0.87) were computed with those
  scripts' loaders and are not printed by them. Figures A–C were drawn from the same numbers for the report; no script in the
  repository makes them. The venue information (impact factors, deadlines) was collected on 2026-11-15 from publisher pages
  and aggregator sites, not from the JCR, and the report says so. The report and deck were generated from the dDTF-GL report
  and deck (2026-11-15) as templates.
- **Review paper, 2026-11-20.** New runs: EEG Conformer (released and braindecode), ATCNet and DeepSleepNet (braindecode)
  on CBraMod's four datasets; CBraMod without pre-training on the SEED and SEED-V subject splits; dDTF-GL+ (the feature-tuning
  search and its final runs, CPU). Tables come from `tools/compare_methods.py`, `compare_seed.py`, `compare_stew.py`,
  `compare_sleepedf.py`, `methods/ddtf-gl/code/tune_report.py` and `tools/flops.json`. Figures A–C were drawn from the same
  numbers for the report; no script in the repository makes them. From this report on, only subject-independent protocols are
  reported (subject-dependent runs stay in `methods/`, marked out of scope). The report and deck were generated from the
  2026-11-17 report and deck as templates.
- **dDTF-GL feature search, 2026-11-29.** New runs, CPU only on mcl-server: ten new feature blocks (wavelet, band-power ratio,
  statistical, coherence) next to dDTF-GL+'s four, chosen on validation subjects only (826 runs), and six selected sets on seeds
  0–4 (270 runs), in `methods/ddtf-gl/experiments/feature-search` (code, runs in `logs/`, results); the repository's
  `gl_plus.fit_predict` runs unchanged. Every new number comes from its `results/report.json`, `screen.json`, `greedy_mi.json`
  and `greedy_all.json` (`code/reproduce.sh collect` recomputes them from `logs/`); dDTF-GL and dDTF-GL+ from the committed logs of
  the dDTF-GL pipeline experiments. Figure C is the 11/20 rank grid with the two new settings added (`code/fs_rank.py`): the
  repository models are read with the loaders of `tools/compare_methods.py`, `compare_stew.py`, `compare_sleepedf.py` and
  `compare_seed.py`, and the new settings' Sleep-EDF κ is recomputed on the 20,976 common test epochs. Figures A–C:
  `code/fs_figs.py` (`results/figures/`, the images in the report and deck). The report and deck were generated from the 2026-11-20
  report and deck as templates by `code/report/make_report.py` and `make_deck.py` (`code/reproduce.sh report`).
- **dDTF-GL per-dataset search, 2026-11-30.** New runs, CPU only on mcl-server (462 validation, 110 test; the runs of the
  11/29 searches were reused): for each of the seven datasets its own greedy search over all 14 feature blocks, then dDTF-GL+'s
  chain stages, then seeds 0–4 of the chosen blocks with the fixed and with the tuned chain (`code/fs_perds.py` in
  `methods/ddtf-gl/experiments/feature-search`). Every number comes from its `results/perds_<target>.json`, `report.json`
  (`pd_feat_<target>`, `pd_full_<target>`) and `ranking_perds.json`; `code/reproduce.sh collect` replays the searches and
  recomputes every score from `logs/`. Figure B is the 11/29 rank grid with the two per-dataset rows added (`code/fs_rank.py
  --perds`). Fixed splits, as the 11/20 grid, not subject K-fold. The report and deck were generated from the 2026-11-29 dDTF-GL
  report and deck as templates by `code/report/make_report_perds.py` and `make_deck_perds.py` (`code/reproduce.sh report`).
- **Subject K-fold, 2026-11-29.** New runs on mcl-server and mcl-server2: every model through each dataset's shared pipeline on
  the pinned subject folds of `tools/folds` (K-fold seeds 0–2, Sleep-EDF-78 seed 0; LOSO seed 0), dDTF-GL and dDTF-GL+ under
  both protocols (CPU), and EEGNet's own paper protocol on BCI-IV-2a. Written while the last runs were going: K-fold lacked
  ATCNet and L-SeqSleepNet on Sleep-EDF-78 and ATCNet's seeds 1–2 on SEED / SEED-V; LOSO lacked Sleep-EDF-78 and ATCNet on
  SEED / SEED-V. The tables are those of SUMMARY.md Section 2 (`tools/folds/summary_tables.py` over `tools/folds/results`,
  written by `collect.py`); the fixed-split scores are SUMMARY.md's as of `2162f544` (`tools/folds/fixed_split.json`); the
  paper-protocol table is SUMMARY.md's. The figures, the report and the deck are made by `tools/folds/report/` (`make_figs.py`,
  `make_report.py`, `make_deck.py`; the deck's first base was the 2026-11-20 deck), so they regenerate when the last runs land.
  Revised on 2026-12-02 and 12-03 with the runs that finished after the meeting (section I says so): ATCNet and L-SeqSleepNet on
  Sleep-EDF-78 under K-fold (L-SeqSleepNet is first there), LaBraM-Base's and CBraMod's Sleep-EDF-78 LOSO, and ATCNet's seeds 1–2 on
  SEED / SEED-V, which complete K-fold.
- **Subject K-fold complete, 2026-12-03.** New: the last K-fold runs (ATCNet's seeds 1–2 on SEED / SEED-V), and the feature
  search's shared and per-dataset settings ranked with every model on the same folds (their K-fold runs from that experiment's
  `fs_cv.py`, made by the other dDTF-GL session on 2026-12-02; `--protocol loso` added 2026-12-03). Written while LOSO was running
  (the new settings, ATCNet on Sleep-EDF-78 on USC CARC, the other Sleep-EDF-78 networks) and before the shared set's SEED-V and
  STEW 3-level runs finished: those cells read "running". Made by `tools/folds/report/make_report_1203.py` and `make_deck_1203.py`
  (the deck from the 2026-11-29 deck), every number computed from `tools/folds/results`. Revised the same day with the feature
  search's motor-imagery set (columns "running" until its runs finish) and each dDTF-GL variant ranked alone with the other
  methods (report Table 5, slide 8; every grid in SUMMARY.md Section 2). Revised again on 2026-12-03 / 04: the K-fold setting of every
  result (report Table 1, slide 3) and what each dDTF-GL variant is and how they differ (report Table 2, slide 4), generated from
  `tools/folds/summary_tables.py` as in SUMMARY.md Section 2 and methods/ddtf-gl/README.md. Revised on 2026-12-04 with the
  motor-imagery set's K-fold runs on all nine settings and the shared set's on SEED-V and STEW 3-level (now first on STEW 3-level,
  level with LaBraM-Base; eight models first somewhere, 7 of 9 firsts within noise), and the plan: the per-dataset set's extension
  (new raw and generated features chosen inside each fold, `feature-search/code/fs_improve.py`) and the nested search, both on CARC.
  Revised again on 2026-12-04 with that extension's results (report Table 6, a new slide 9; the deck now has 12 slides, its base
  made by duplicating slide 8 with the pptx skill's `add_slide.py`): Sleep-EDF-78 κ 0.701 → 0.738 with the ±2 neighbouring epochs,
  no gain on motor imagery or MentalArithmetic. Later on 12-04: ATCNet's Sleep-EDF-78 LOSO (CARC, all 78 folds) added, and section I's
  K-fold run count corrected to K-fold network runs only (668; it had included the LOSO runs). Revised on 2026-12-05: the per-dataset
  set on SEED-V and STEW 3-level (searched 2026-12-04; now first on SEED, SEED-V and both STEW tasks, clearly on the STEW tasks; six
  models first somewhere, 6 of 9 firsts within noise) and every network's Sleep-EDF-78 LOSO but L-SeqSleepNet's; the fixed-split
  "first place changes" count now compares only models with both scores. Revised on 2026-12-06 with compute: inference FLOPs per
  sample of every model and dDTF-GL variant (report Table 7, slide 10; `tools/count_flops.py`, `tools/flops_gl.py`) and, per setting,
  the dDTF-GL variant with the fewest FLOPs at the best variant's rank (report Table 8, slide 11); the deck now has 14 slides. Revised on 2026-12-07
  with the best dDTF-GL setting per dataset (best rank alone with the other methods; on equal rank, fewer FLOPs), its features and
  settings, and every other method's input, rank and FLOPs (report Table 9; slides 12-13; SUMMARY.md), and drawn as rank against FLOPs
  per dataset (report Figure C, slide 14; `docs/figures/subject-cv_rank_vs_flops.png` in SUMMARY.md), and the feature pool of the
  dDTF-GL variants: every feature, in- or cross-channel, raw or generated, size, and which variant used it (report Appendix A, slide 17;
  SUMMARY.md and methods/ddtf-gl/README.md); the deck now has 18 slides. Revised on 2026-12-08 with the XGBoost tuning of the
  settings below the top three (BCI-IV-2a, Sleep-EDF-78): no gain and no rank change (a lead under report Table 6, a finding on slide 9).

- **dDTF-GL where it trails, 2026-12-08.** The first report in a folder of its own (`reports/2026-12-08_ddtf-gl-improvement/`);
  from now on each meeting's report and slides get a new dated folder, and earlier ones are not revised. It covers the work since the
  2026-12-03 meeting, which had been added to the 12/3 report as revisions (see above): the per-dataset set extended on CARC
  (`feature-search/code/fs_improve.py`), the XGBoost tuning of the settings below the top three (`code/fs_xgb.py`, CARC, 2026-12-07 /
  08), FLOPs per sample, the best dDTF-GL setting per dataset with every method, the feature pool, and the status of the nested search
  (37 of 52 folds) and LOSO (paused on mcl-server from 2026-12-06). Made by `tools/folds/report/make_report_1208.py` (formatting from
  the 2026-11-20 report) and `make_deck_1208.py` (first from the 12/3 deck with its fixed-split slide removed and its slide 9
  duplicated for the XGBoost slide, pptx skill `add_slide.py` / `clean.py`; since then from its own output), figures from
  `make_figs.py` (the report's Figure B is the 12/3 report's Figure C); every number from `tools/folds/results`.

- **dDTF-GL where it trailed, 2026-12-10.** In its own folder (`reports/2026-12-10_ddtf-gl-sleep-bci/`). New runs on USC CARC (CPU):
  fs_improve2.py rounds 2 (both datasets) and 3 (BCI-IV-2a), fs_stage2.py (Sleep-EDF-78); the new feature blocks were extracted on
  mcl-server2 (BCI-IV-2a's data relayed from mcl-server, which was not used for computing). The training rule agreed on 2026-12-08:
  every ranked model trains on the training subjects only; training + validation is a side result. Made by
  `tools/folds/report/make_report_1210.py` (formatting from the 2026-11-20 report) and `make_deck_1210.py` (first from the 12/8 deck,
  slides reordered and the rest dropped with the pptx skill's clean.py; since then from its own output), Figure A by
  `make_figs_1210.py` (also `docs/figures/subject-cv_sleep_improved.png` in SUMMARY.md); every number from
  `tools/folds/results/improve_rounds.json` (`tools/folds/improve_rounds.py`) and `tools/folds/results`.

- **dDTF-GL on BCI-IV-2a, 2026-12-11.** In its own folder (`reports/2026-12-11_ddtf-gl-bci/`). New runs on USC CARC (CPU):
  fs_improve2.py --round 4 on BCI-IV-2a; the new `erp` and mirrored blocks were extracted on mcl-server2 and checked (mirrored asymmetry =
  minus the original, mirrored waveforms = channel-swapped originals). The mirrored training trials are an augmentation the networks'
  shared trainer did not use; the report gives the setting with and without it. Made by `tools/folds/report/make_report_1211.py`
  (formatting from the 2026-11-20 report) and `make_deck_1211.py` (first from the 12/10 deck, slides reordered and one dropped with the
  pptx skill's clean.py; since then from its own output), Figure A by `make_figs_1211.py` (also
  `docs/figures/subject-cv_bci_improved.png`); every number from `tools/folds/results/improve_rounds.json`, the round-4 records,
  `tools/flops_gl.json` and `tools/flops.json`.
  Revised the same day at the user's request: the main BCI-IV-2a result is the setting without augmentation (+ xDAWN, 0.528, third;
  every fold chose it among the candidates without augmentation), the mirrored trials are reported apart, and run and fold counts
  stand next to the p-values (report Table 5, slide 7: on BCI-IV-2a the 9 runs are 3 independent folds).

## Templates

`templates/weekly-report-template.docx` is the blank lab report template. There is no blank slide
template: the file called "Weekly Slide Template.pptx" in the original CBraMod folder is the EEG Conformer
deck, filed above as `2026-09-24_eeg-conformer_weekly-slides.pptx`.
