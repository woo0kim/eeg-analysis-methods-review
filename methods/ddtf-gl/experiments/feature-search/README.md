# dDTF-GL feature search: one feature set for every dataset, and one for motor imagery

Can dDTF-GL and dDTF-GL+ do better with other features, above all on motor imagery, and does one feature representation work on at
least three datasets (simpler wins ties)? Ten new feature blocks in the four families asked for (wavelet features, band-power ratios,
statistical features, a coherence matrix) join dDTF-GL+'s four. dDTF-GL's chain stays fixed while features are compared; the blocks
are chosen on the validation part of each subject-independent protocol only, and the selected sets then run on seeds 0–4 and are
scored on the test subjects exactly as dDTF-GL and dDTF-GL+ in the same pipelines ([feature-tuning](../feature-tuning)). Report and
deck: [docs/reports/ddtf-gl/2026-11-29](../../../../docs/reports/ddtf-gl/2026-11-29_ddtf-gl_weekly-report.docx).

Code: [code/fs_features.py](code/fs_features.py) (the new blocks), [fs_run.py](code/fs_run.py) (one run: the repository's
`gl_plus.fit_predict` on a mix of blocks, unchanged), [fs_search.py](code/fs_search.py) (screen, greedy searches, final runs),
[fs_common.py](code/fs_common.py) (targets, paths, scores), [fs_collect.py](code/fs_collect.py) (every result recomputed from
`logs/`), [fs_rank.py](code/fs_rank.py) (the rank grid), [fs_figs.py](code/fs_figs.py) (the report's Figures A–C),
[report/make_report.py](code/report/make_report.py) and [make_deck.py](code/report/make_deck.py) (the report and deck).

**Protocol.** The fixed subject-independent splits of SUMMARY.md's 11/20 rank grid (CBraMod's splits, STEW's shared 7 folds,
Sleep-EDF-78's 62 / 8 / 8 subjects, SEED's subject split). Since 2026-11-29 the repository's protocol is subject K-fold
([subject-cv](../subject-cv)); the two new sets have not been run there yet.

## Best settings

| Setting | Blocks | Chain | Use |
|---|---|---|---|
| **Shared set** | `wav+wava+asym+statt`: wavelet sub-band energy, the slow waveform below ~4 Hz, left–right band-power asymmetry, 1-s variance and Hjorth parameters (`asym` is left out on Sleep-EDF-78, which has no left / right pairs; `statt` on SEED, whose 1-s windows have no segments) | standardise, all features (no DFT selection, no AXB), LNT projections, XGBoost depth 3, 500 trees, learning rate 0.1 | one configuration for every dataset |
| **Motor imagery set** | `wava+rtime+asym`: the slow waveform, band power of each 1-s segment relative to the window, asymmetry | the same | BCI-IV-2a only: on PhysioNet-MI the shared set is higher (0.620 vs. 0.604) |

The shared set is 1,001–4,140 input features per window (592 on Sleep-EDF-78's two channels); a run takes 85 s (MentalArithmetic) to
44 min (SEED) on 3 CPU threads. No dDTF, graph or coherence block was selected by either search.

## Feature blocks

Every window of the existing feature caches, in their order (fs_features.py). S = whole seconds in the window; bands = DGCNN's five
(1–3, 4–7, 8–13, 14–30, 31–50 Hz); L = DWT level (db4), the level whose approximation band ends at or below ~4 Hz (L = 5 at 200 Hz,
4 at 128 Hz).

| Block | Family | Per window | Size |
|---|---|---|---|
| `wav` | wavelet | per channel and DWT sub-band: log mean energy, relative energy, kurtosis of the coefficients | 3 · C · (L + 1) |
| `wavt` | wavelet | log mean energy of each sub-band in each of S equal parts | C · (L + 1) · S |
| `wava` | wavelet | the approximation coefficients themselves: the slow, time-locked waveform below ~4 Hz | C · ⌈T / 2^L⌉ |
| `ratio` | band-power ratio | log power ratio of every pair of the five bands, per channel | 10 · C |
| `rtime` | band-power ratio | log band power of each 1-s segment minus that of the whole window | 5 · C · S |
| `asym` | band-power ratio | log band power left minus right for homologous pairs (C3 / C4, …), window and each 1-s segment | 5 · P · (1 + S) |
| `stat` | statistical | per channel: log variance, skewness, kurtosis, Hjorth mobility and complexity, log line length, zero-crossing rate, log peak-to-peak | 8 · C |
| `statt` | statistical | log variance, Hjorth mobility and complexity of each 1-s segment | 3 · C · S |
| `coh` | coherence | magnitude-squared coherence of every channel pair, mean over each band (Welch, 1-s Hann segments) | 5 · C (C − 1) / 2 |
| `icoh` | coherence | \|imaginary coherency\| of every pair and band (blind to zero-lag volume conduction) | 5 · C (C − 1) / 2 |
| `ddtf`, `graph`, `spec`, `spect` | dDTF-GL+'s | the dDTF maps, their graph summaries, window and 1-s band power ([feature-tuning](../feature-tuning)) | |

A block a dataset cannot have is skipped there and the run uses the rest: `asym` on Sleep-EDF-78 (Fpz-Cz, Pz-Oz), `wavt`, `rtime` and
`statt` on SEED (1-s windows). Sizes per dataset: `logs/stages/features_*.log`.

## Search

Validation only; the score is the checkpoint metric every model of the pipeline is selected on (κ; AUROC on Mumtaz2016 and
MentalArithmetic), as in [feature-tuning](../feature-tuning), pooled over folds (STEW) and averaged over the search seeds:

| Target | Protocol | Validation part | Search seeds |
|---|---|---|---|
| BCI-IV-2a, MentalArithmetic | CBraMod's subject split | CBraMod's validation subjects | 0, 1 |
| PhysioNet-MI, Mumtaz2016 | CBraMod's subject split | its validation subjects | 0 |
| STEW rest vs. task | shared 7-fold GroupKFold, 4-s windows | the next fold | 0, all 7 folds |
| Sleep-EDF-78 | the shared 62 / 8 / 8 split | the 8 validation subjects | 0 |
| SEED | the subject split | 3 validation subjects | 0 (every 4th training window; the final runs use all) |

1. **Screen**: every block alone on every target that has it (93 configurations).
2. **Greedy, motor imagery**: start from the best single block; add the block that raises the mean validation κ of BCI-IV-2a and
   PhysioNet-MI most; stop when the gain is below 0.005.
3. **Greedy, all seven targets**: the objective is each target's share of its best single block's above-chance score
   ((score − chance) / (best single block − chance)), averaged over the seven targets, so every dataset counts equally; pool: the 11
   blocks that lead or come close somewhere; stop when the gain is below 0.01.
4. **Final runs** of the selected sets and their simpler steps, seeds 0–4, scored on the test subjects.

826 validation runs and 270 test runs, all with the same chain.

## Results

`results/results.txt` (fs_collect.py); mean ± SD over seeds 0–4, Welch's t-test.

**Search.** `wav` is the broadest single block (0.80 of each target's best on average); `wava` owns motor imagery (validation κ 0.334
and 0.375, 2.4 and 1.8 times the next block) and is weak elsewhere. The all-target search went `wav` 0.803 → +`wava` 0.957 →
+`asym` 0.987 → +`statt` 0.998; the best fifth block (+`stat`, 0.995) did not raise it, so the search ended at four blocks. The
motor-imagery search went `wava` 0.354 → +`asym` 0.367 → +`rtime` 0.383 and stopped (+`graph` 0.379).

**Test.** The shared set against dDTF-GL, dDTF-GL+ and the best other model of the pipeline (Welch p of the shared set against
dDTF-GL+):

| Target (metric) | dDTF-GL | dDTF-GL+ | Shared set | vs. dDTF-GL+ (p) | Best other model |
|---|---|---|---|---|---|
| BCI-IV-2a (balanced acc.) | 0.3276 ± 0.0084 | 0.3347 ± 0.0054 | **0.3738 ± 0.0045** | +0.039 (< 0.001) | EEGNet 0.5288 |
| PhysioNet-MI (balanced acc.) | 0.3274 ± 0.0055 | 0.4904 ± 0.0072 | **0.6203 ± 0.0072** | +0.130 (< 0.001) | CBraMod 0.6265 (level, p = 0.17) |
| Mumtaz2016 (balanced acc.) | 0.9192 ± 0.0025 | **0.9213 ± 0.0035** | 0.9031 ± 0.0006 | −0.018 (< 0.001) | DGCNN 0.9619 |
| MentalArithmetic (balanced acc.) | 0.5833 ± 0.0282 | 0.7097 ± 0.0259 | **0.7361 ± 0.0210** | +0.026 (0.12) | ATCNet 0.6951 |
| STEW rest vs. task (accuracy) | 0.7398 ± 0.0043 | **0.8191 ± 0.0024** | 0.8149 ± 0.0027 | −0.004 (0.031) | LaBraM-Base 0.8179 |
| Sleep-EDF-78 (κ, all 21,080 test epochs) | 0.5590 ± 0.0006 | **0.7211 ± 0.0009** | 0.7100 ± 0.0014 | −0.011 (< 0.001) | LaBraM-Base 0.7727 (common test set) |
| SEED, subject split (balanced acc.) | 0.5237 ± 0.0015 | **0.5473 ± 0.0052** | 0.5459 ± 0.0047 | −0.001 (0.67) | LaBraM-Base 0.5822 |

Motor imagery set: **0.5085 ± 0.0059** on BCI-IV-2a (+0.174 over dDTF-GL+, p < 0.001; level with EEGNet 0.5288, p = 0.32) and
0.6035 ± 0.0055 on PhysioNet-MI; elsewhere it is far lower (Mumtaz2016 0.882, MentalArithmetic 0.506, STEW 0.750, Sleep-EDF κ 0.604,
SEED 0.375). `wava` alone: 0.390 and 0.593.

**Rank grid** (`results/ranking.txt`, `results/figures/fig_ranks_doc.png`): SUMMARY.md's 11/20 grid of the fixed splits, with the two
new settings added (Sleep-EDF-78 on the 20,976 common test epochs). The shared set ranks 8th of 11 on BCI-IV-2a, 2nd on PhysioNet-MI,
5th on Mumtaz2016, 1st on MentalArithmetic, 3rd on STEW rest vs. task, 3rd on SEED and 7th of 12 on Sleep-EDF-78. Mean rank over the
seven settings every row has: LaBraM-Base 3.71, **shared set 4.14**, ATCNet, CBraMod and dDTF-GL+ 4.57, DGCNN 6.71, DeepSleepNet
7.29, EEGNet 7.57, EEG Conformer 7.86, motor imagery set 8.00, dDTF-GL 8.43. STEW 3 levels and SEED-V were not run (n.r. in the
grid); they rank the repository's nine models only.

- **One set is enough on most datasets.** The shared set is above dDTF-GL on 6 of 7 targets and above or level with dDTF-GL+ on 4
  (both motor-imagery datasets, MentalArithmetic, SEED), within 0.02 on the other three, with one configuration instead of a search
  per dataset.
- **Motor imagery is where the new blocks pay.** The slow waveform (`wava`) carries it: PhysioNet-MI rises from 0.49 to 0.62 (level
  with CBraMod, the best model there), BCI-IV-2a from 0.33 to 0.37 with the shared set and to 0.51 with the motor imagery set (level
  with EEGNet).
- **Each step of the shared set helps somewhere.** Against its three-block step (`wav+wava+asym`), adding `statt` gives +0.017 on
  BCI-IV-2a, +0.013 on Mumtaz2016, +0.005 on STEW and +0.004 κ on Sleep-EDF-78 (p ≤ 0.025), level elsewhere (p ≥ 0.74).
- **Connectivity was never chosen.** No dDTF, graph or coherence block was selected; the best fourth block of the motor-imagery
  search was `graph`, and it lowered the score.

## Caveats

- The chain was fixed. dDTF-GL+ tuned its chain per dataset, so part of the shortfall on Mumtaz2016, STEW and Sleep-EDF-78 may be
  the chain, not the features.
- On Mumtaz2016 the validation AUROC is at least 0.95 for 12 of the 14 blocks (1.000 for `ddtf` and `graph`), so that target barely
  steers the all-target search.
- `wava` is the waveform below ~4 Hz; on motor imagery it may partly carry eye or movement artefacts locked to the cue. Not checked.
- Sleep-EDF-78 κ recomputed from the committed predictions on all test epochs differs from SUMMARY.md's in the fourth decimal
  (dDTF-GL 0.5590 vs. 0.5595), which uses the 20,976 common epochs; the rank grid uses the common epochs for every model.

## Reproducing

```bash
code/reproduce.sh collect    # results/ recomputed from logs/ (compared with results/), the rank grid and Figures A-C; no data
code/reproduce.sh report     # the 2026-11-29 report and deck from results/, into results_rerun/
code/reproduce.sh train      # the new features, the screen, both searches and the final runs (CPU; see the script)
```

`collect` needs numpy, scipy and scikit-learn (matplotlib for the figures); every committed value is reproduced (largest difference
3e-16) and every run directory in `logs/` is read. `report` rebuilds the report and deck identical, part for part, to the files in
`docs/reports/ddtf-gl`.

## Layout

`results/screen.json` (every block's validation score), `greedy_mi.json` and `greedy_all.json` (each step's candidates and scores),
`val_extra.json` (the union of the two sets), `finals.json` (the sets run on seeds 0–4), `report.json` (their test scores, Δ and p
against dDTF-GL and dDTF-GL+), `baselines.json` (dDTF-GL, dDTF-GL+ from the pipeline experiments' committed runs),
`sleepedf_common.json` (Sleep-EDF-78 κ on the common test epochs), `ranking.json` / `ranking.txt` (the rank grid), `results.txt`,
`figures/`; `logs/<target>/{search,final}/<config id>__fold<k>__s<seed>/` (`metrics.json`, `test_preds.npz` with the validation and
test predictions, `log.txt`), `logs/stages/` (the feature extraction and search logs).

## Run configuration and provenance

CPU only: mcl-server (2× Xeon E5-2620 v3, shared), 3 threads per run, 2–6 runs at a time; Python env `ddtf-gl` (`../../env`;
scikit-learn 1.9.1, XGBoost 3.4.2, numpy 2.4.6, PyWavelets 1.8.0). Features in `$FS_WORK/features/<dataset>/<block>` (15 GB, not
committed); dDTF-GL+'s blocks read from the feature-tuning caches (`$GL_WORK`). The code ran from a copy of `methods/ddtf-gl/code`
identical to the working tree of 2026-11-29 (`gl_plus.py`, `protocols.py`); with LNT as the only projection the subject groups that
changed there are not used. Runs: 2026-11-28 19:33 to 11-29 16:47 (UTC) in `~/gl-feature-search` on mcl-server; 162 run-hours in
total (search 123, final runs 40).
