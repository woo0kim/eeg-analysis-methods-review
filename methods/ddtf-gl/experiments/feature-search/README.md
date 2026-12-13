# dDTF-GL feature search: one feature set for every dataset, one for motor imagery, and one per dataset

Can dDTF-GL and dDTF-GL+ do better with other features, above all on motor imagery, and does one feature representation work on at
least three datasets (simpler wins ties)? Ten new feature blocks in the four families asked for (wavelet features, band-power ratios,
statistical features, a coherence matrix) join dDTF-GL+'s four. dDTF-GL's chain stays fixed while features are compared; the blocks
are chosen on the validation part of each subject-independent protocol only, and the selected sets then run on seeds 0–4 and are
scored on the test subjects exactly as dDTF-GL and dDTF-GL+ in the same pipelines ([feature-tuning](../feature-tuning)). Reports
and decks: [2026-11-29](../../../../docs/reports/ddtf-gl/2026-11-29_ddtf-gl_weekly-report.docx) (the shared and motor imagery sets),
[2026-11-30](../../../../docs/reports/ddtf-gl/2026-11-30_ddtf-gl_weekly-report.docx) (blocks and chain chosen per dataset).

Code: [code/fs_features.py](code/fs_features.py) (the new blocks), [fs_run.py](code/fs_run.py) (one run: the repository's
`gl_plus.fit_predict` on a mix of blocks, unchanged), [fs_search.py](code/fs_search.py) (screen, greedy searches, final runs),
[fs_common.py](code/fs_common.py) (targets, paths, scores), [fs_collect.py](code/fs_collect.py) (every result recomputed from
`logs/`), [fs_rank.py](code/fs_rank.py) (the rank grid), [fs_figs.py](code/fs_figs.py) (the report's Figures A–C),
[report/make_report.py](code/report/make_report.py) and [make_deck.py](code/report/make_deck.py) (the 11/29 report and deck);
[fs_perds.py](code/fs_perds.py) (the per-dataset search), [report/make_report_perds.py](code/report/make_report_perds.py),
[make_deck_perds.py](code/report/make_deck_perds.py) and [perds_data.py](code/report/perds_data.py) (the 11/30 report and deck).

**Protocol.** The fixed subject-independent splits of SUMMARY.md's 11/20 rank grid (CBraMod's splits, STEW's shared 7 folds,
Sleep-EDF-78's 62 / 8 / 8 subjects, SEED's subject split). Since 2026-11-29 the repository's protocol is subject K-fold
([subject-cv](../subject-cv)); none of the new settings has been run there yet.

## Best settings

| Setting | Blocks | Chain | Use |
|---|---|---|---|
| **Shared set** | `wav+wava+asym+statt`: wavelet sub-band energy, the slow waveform below ~4 Hz, left–right band-power asymmetry, 1-s variance and Hjorth parameters (`asym` is left out on Sleep-EDF-78, which has no left / right pairs; `statt` on SEED, whose 1-s windows have no segments) | standardise, all features (no DFT selection, no AXB), LNT projections, XGBoost depth 3, 500 trees, learning rate 0.1 | one configuration for every dataset |
| **Motor imagery set** | `wava+rtime+asym`: the slow waveform, band power of each 1-s segment relative to the window, asymmetry | the same | BCI-IV-2a only: on PhysioNet-MI the shared set is higher (0.620 vs. 0.604) |
| **Per dataset** | each dataset's own greedy pick ([below](#per-dataset-search)): BCI-IV-2a `wava+rtime+asym`, PhysioNet-MI `wav+wava+rtime`, Mumtaz2016 `graph`, MentalArithmetic `wav+asym`, STEW `wav+coh`, Sleep-EDF-78 `wav+ratio+rtime`, SEED `wav+stat` | dDTF-GL+'s chain stages on top: changed on BCI-IV-2a, MentalArithmetic, STEW and Sleep-EDF-78 | the best scores, at the price of a search per dataset |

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

## Per-dataset search

(2026-11-30, [code/fs_perds.py](code/fs_perds.py).) dDTF-GL+ chose its blocks among six preset sets of its four blocks and tuned its
chain; the shared set chose from all 14 blocks, once for every dataset, with the chain fixed. Here each dataset gets its own greedy
search over the blocks it has, on validation data only and with the chain fixed: start from its best single block in the screen, add
the block that raises its validation score most, stop below +0.005; candidates within 0.001 are tied and the lowest validation log
loss wins (this only decides Mumtaz2016: `ddtf` and `graph` both reach AUROC 1.000 alone, and all 13 additions to `graph` 0.999 or more). Then dDTF-GL+'s chain stages run on the chosen
blocks with tune.py's candidates and rule (projections, then DFT / AXB, then XGBoost; a candidate replaces the chain only with a
strictly higher validation score), and the blocks run on seeds 0–4 with the fixed chain (`pd_feat_<target>`) and with the tuned chain
(`pd_full_<target>`). 462 new validation runs and 110 test runs; the runs of the screen and both greedy searches were reused.

| Dataset | Blocks (validation score after each step) | Chain chosen (validation) | dDTF-GL+ | Shared set | Per-dataset blocks | + tuned chain (p vs. dDTF-GL+) | Best other model |
|---|---|---|---|---|---|---|---|
| BCI-IV-2a | `wava` 0.334 → +`asym` 0.357 → +`rtime` 0.372 | LNT + LDA + both SVMs; depth 6, 1,000 trees, lr 0.05 (0.394) | 0.3347 | 0.3738 | 0.5085 | **0.5174** (< 0.001) | EEGNet 0.5288 (level, p = 0.55) |
| PhysioNet-MI | `wava` 0.375 → +`wav` 0.400 → +`rtime` 0.422 | unchanged | 0.4904 | **0.6203** | 0.6159 | 0.6159 (< 0.001) | CBraMod 0.6265 |
| Mumtaz2016 | `graph` 1.000 (tie-break) | unchanged | **0.9213** | 0.9031 | 0.9190 | 0.9190 (0.26) | DGCNN 0.9619 |
| MentalArithmetic | `wav` 0.964 → +`asym` 0.972 | AXB on (0.973) | 0.7097 | 0.7361 | 0.7632 | **0.7708** (0.029) | ATCNet 0.6951 |
| STEW rest vs. task | `coh` 0.687 → +`wav` 0.748 | LNT + LDA + both SVMs; depth 6, 1,000 trees, lr 0.05 (0.759) | 0.8191 | 0.8149 | 0.8725 | **0.8744** (< 0.001) | LaBraM-Base 0.8179 |
| Sleep-EDF-78 (κ) | `wav` 0.604 → +`rtime` 0.615 → +`ratio` 0.628 | LNT + LDA; depth 6, 1,000 trees, lr 0.05 (0.636) | 0.7211 | 0.7100 | 0.7210 | **0.7309** (< 0.001) | LaBraM-Base 0.7727 (common epochs) |
| SEED, subject split | `stat` 0.347 → +`wav` 0.365 | unchanged | 0.5473 | 0.5459 | **0.5588** | 0.5588 (0.005) | LaBraM-Base 0.5822 |

Rank grid with the two per-dataset rows (`results/ranking_perds.txt`, `results/figures/fig_ranks_perds_doc.png`; Sleep-EDF-78 on the
common epochs): mean rank over the seven settings, per-dataset blocks with tuned chain 3.29, with fixed chain 3.71, LaBraM-Base 5.14,
shared set 5.86, CBraMod 6.00, dDTF-GL+ 6.14, ATCNet 6.29. With the tuned chain it is first on MentalArithmetic and STEW, third on
BCI-IV-2a and SEED, fourth on PhysioNet-MI, fifth on Mumtaz2016 and sixth of 14 on Sleep-EDF-78.

- **The blocks do the work.** Above dDTF-GL+ on six of seven datasets (level on Mumtaz2016); the chain stages changed the chain on
  four and add +0.002 to +0.010 on test there.
- **Coherence for STEW.** `coh` is STEW's best single block. The shared search tried it (at its step 2, `wav+wava+coh` raised STEW's
  validation κ to 0.733, against 0.621 with `asym`) but it lowered both motor imagery datasets, MentalArithmetic and SEED. On its own
  search STEW reaches 0.874, +0.055 over dDTF-GL+ and +0.056 over LaBraM-Base.
- **Motor imagery.** BCI-IV-2a picks the motor imagery set again, and the tuned chain brings it level with EEGNet. PhysioNet-MI's own
  pick is level with the shared set (p = 0.33).
- **Mumtaz2016 is a tie-break.** Validation cannot separate the candidates; the pick, `graph`, is level with dDTF-GL+ (whose blocks
  are `ddtf` + `graph`).
- **Small sets.** One to three blocks per dataset; `wav` is in five of the seven.

## Subject K-fold

**Names in the repository's tables.** Shared set: `dDTF-GL shared set` (model `ddtf-gl-shared`). Per-dataset blocks with the tuned
chain: `dDTF-GL per-dataset set` (`ddtf-gl-pd`; dDTF-GL+'s per-dataset tuning, extended from its 4 blocks to these 14). Motor imagery
set: `dDTF-GL motor-imagery set` (`ddtf-gl-mi`). The per-dataset search nested inside each K-fold fold: `dDTF-GL+ per dataset, nested`
(`ddtf-gl-nested`, [code/fs_nested.py](code/fs_nested.py)). Each is defined next to dDTF-GL and dDTF-GL+ in
[SUMMARY.md, The dDTF-GL variants](../../../../SUMMARY.md#the-ddtf-gl-variants); the folds, seeds and scoring are in
[SUMMARY.md, K-fold setting](../../../../SUMMARY.md#k-fold-setting).

**Added 2026-12-03 / 04** (with every other model's subject-cv runs): LOSO for the shared and per-dataset sets (`fs_cv.py --protocol
loso`); the shared set on SEED-V and STEW 3 levels, which the search did not cover (`fs_common.EXTRA`), and the per-dataset search on
those two (`fs_search.py screen --targets`, `fs_perds.py --targets`); the motor imagery set on every dataset (`fs_cv.py --models
ddtf-gl-mi`); and the nested search (`fs_nested.py`, one CARC Slurm task per dataset and outer fold: inner 3-fold cross-validation
over the fold's training and validation subjects, `methods/ddtf-gl/code/protocols.py` `nested:<k>:<j>`). Their results enter the
tables as their runs finish.

(2026-12-02, [code/fs_cv.py](code/fs_cv.py), [fs_cv_report.py](code/fs_cv_report.py).) The repository's protocol since 2026-11-29:
the shared set (`ddtf-gl-shared`) and the per-dataset blocks with the tuned chain (`ddtf-gl-pd`) on the pinned K-fold folds of
[tools/folds](../../../../tools/folds), with every other model's seeds (0–2; Sleep-EDF-78 seed 0; STEW seeds 0–4, whose K-fold folds are
its existing 7, so its runs are the final runs above under K-fold names). Both configurations were chosen on the fixed splits'
validation subjects and are reused, as dDTF-GL+'s is in [subject-cv](../subject-cv); some of those subjects are test subjects here (a
mild advantage). 158 new runs and the 70 STEW runs, in `logs/<target>/cv/`; ranked with every model's exported subject-cv runs by the
repository's `tools/folds/collect.py` and `summary_tables.py` (`results/cv.txt`): score pooled over the folds of a seed, mean over
seeds, Wilcoxon p against the best over the (seed, fold) runs.

| Dataset (metric) | Per dataset: score (rank / n) | Shared set (rank / n) | Best model (score) | dDTF-GL+ (rank) |
|---|---|---|---|---|
| BCI-IV-2a (balanced acc.) | 0.5011 (5 / 11), p = 0.008 | 0.4996 (6 / 11) | EEG Conformer 0.5502 | 0.3567 (10) |
| PhysioNet-MI (balanced acc.) | 0.5992 (3 / 11), p < 0.001 | 0.5979 (4 / 11) | CBraMod 0.6125 | 0.4595 (10) |
| Mumtaz2016 (balanced acc.) | 0.8638 (4 / 11), p = 0.14 | 0.8670 (3 / 11), p = 0.52 | dDTF-GL 0.8713 | 0.8686 (2) |
| MentalArithmetic (balanced acc.) | 0.6518 (4 / 11), p = 0.72 | **0.6626 (2 / 11)**, p = 0.98 | LaBraM-Base 0.6654 | 0.6506 (5) |
| STEW rest vs. task (accuracy) | **0.8744 (1 / 11)** | 0.8149 (4 / 11) | per dataset | 0.8191 (2) |
| Sleep-EDF-78 (κ) | 0.7011 (6 / 12), p = 0.002 | 0.6790 (8 / 12) | L-SeqSleepNet 0.7502 | 0.6757 (9) |
| SEED (balanced acc.) | **0.5509 (1 / 11)** | 0.5500 (2 / 11), p = 0.76 | per dataset | 0.5409 (3) |

Mean rank over the seven datasets: per dataset 3.43, shared set 4.14, LaBraM-Base 4.57, ATCNet 5.57, CBraMod and dDTF-GL+ 5.86, DGCNN
6.86, DeepSleepNet 7.14, dDTF-GL and EEGNet 8.00, EEG Conformer 8.14. Against dDTF-GL+ the two settings gain most on motor imagery
(BCI-IV-2a +0.14, PhysioNet-MI +0.14); both are first or second on SEED; across subjects the shared set is within 0.002 of the
per-dataset blocks or above them everywhere except STEW (coherence: −0.059) and Sleep-EDF-78 (−0.022). Other models' subject-cv runs are read from the repository's exports as of
2026-12-03 (every model with all its seeds on these seven datasets).

## The per-dataset set, extended (2026-12-04)

Model `ddtf-gl-pdx` ("dDTF-GL per-dataset set, extended"), run where the per-dataset set ranked third or lower alone with the other
models under subject K-fold (BCI-IV-2a, PhysioNet-MI, MentalArithmetic, Sleep-EDF-78). Window lengths are unchanged: the same samples
as every model.

- **New raw blocks** ([code/fs_features.py](code/fs_features.py) `KINDS2`, not in the 14-block search): `ent` (per channel: spectral
  entropy, 95 % spectral edge, spectral centroid, 1/f exponent and offset, permutation entropy with delays 1 and 4, Higuchi / Katz /
  Petrosian fractal dimension; 10 × C), `wpli` (weighted phase lag index of every channel pair and band; 5 × C (C − 1) / 2), `fbcov`
  (band covariances in nine bands from 1 to 40 Hz; read only by the generated features).
- **Generated features** ([code/fs_gen.py](code/fs_gen.py), `fs_run.py --gen`), fitted on the run's training subjects only:
  `ts` (tangent space of the band covariances at their log-Euclidean training mean), `csp` (filter-bank CSP log-variance shares),
  `ctx<K>` (Sleep-EDF-78: the blocks of the K epochs before and after, inside the 20-epoch sequence the sleep networks are trained
  and tested on), `hmm` (Sleep-EDF-78: forward-backward smoothing of the probabilities over that sequence, with transitions counted on
  the training sequences).
- **Selection** ([code/fs_improve.py](code/fs_improve.py)): seven candidates per dataset, fixed before any run (the per-dataset set
  alone or plus `ts`, `csp`, both, `wpli`, `ent`, all four; Sleep-EDF-78: plus `ctx1`, `ctx2`, `hmm`, `ctx2` + `hmm`, `ent`, `ent` +
  `ctx2` + `hmm`), with the per-dataset set's blocks and chain. Each outer fold picks one by 3-fold inner cross-validation over its
  non-test subjects (`protocols.py nested:3:<j>`, the selection metric of the search); every candidate also runs on every fold and seed
  as an ablation (`logs/<target>/improve/fold<k>/<candidate>__s<seed>/`; per-fold records `results/improve/<target>__fold<k>.json`).
- **Runs:** USC CARC Discovery CPU nodes (`oneweek` partition, 20 cores), in a conda environment cloned from mcl-server's `ddtf-gl`
  (same builds; a mcl-server run re-run there gives identical predictions); the per-dataset set's own K-fold runs are reused as the
  base candidate's final runs.

Result (Wilcoxon over the (seed, fold) runs against the per-dataset set): Sleep-EDF-78 κ 0.701 → **0.738** (p = 0.002; ±2-epoch
context chosen in all 10 folds; level with every sleep model but L-SeqSleepNet, p = 0.027); PhysioNet-MI 0.599 → 0.601 (p = 0.03);
BCI-IV-2a 0.501 → 0.495 (p = 0.11); MentalArithmetic 0.652 → 0.632 (p = 0.60; the folds split between CSP and tangent space, which
score 0.690 and 0.631 over all folds in the ablation). The full table and ablation:
[SUMMARY.md, The per-dataset set, extended](../../../../SUMMARY.md#the-per-dataset-set-extended).

## XGBoost tuning (2026-12-08)

For the two settings where the best variant stays below the top three (BCI-IV-2a: the shared and per-dataset sets; Sleep-EDF-78: the
per-dataset set with the ±2-epoch context), [code/fs_xgb.py](code/fs_xgb.py) tunes only the XGBoost classifier: the base unchanged,
early stopping alone, and 16 settings drawn once with a pinned seed (depth, min_child_weight, subsample, colsample_bytree, L2, class
weights; learning rate 0.03, up to 3,000 trees, early stopping on the fold's validation subjects, `gl_plus.fit_predict(xgb=, es_eval=)`,
`fs_run.py --xgb`). Each fold and seed keeps the candidate with the best validation κ (models `ddtf-gl-*-xgb`); every candidate's runs
are in `logs/<target>/xgbtune/`, the per-fold records in `results/xgbtune/`. Result: no gain and no rank change (BCI-IV-2a 0.500 →
0.496 and 0.501 → 0.503, Sleep-EDF-78 κ 0.738 → 0.736; p ≥ 0.17); with hindsight the best candidate adds at most 0.004
([SUMMARY.md](../../../../SUMMARY.md#xgboost-tuning-bci-iv-2a-sleep-edf-78), `tools/folds/xgb_summary.py`).

## Second and third improvement rounds (2026-12-08 to 12-10)

[code/fs_improve2.py](code/fs_improve2.py) adds candidates, fixed before any run, on the two settings where the best variant stayed
below the top three, chosen per fold by 3-fold inner CV over the non-test subjects (as fs_improve.py); every candidate's finals run
trained on the training subjects (ranked, as every network) and on training + validation (`--trainval`, a side result).

- Sleep-EDF-78 (round 2, model `ddtf-gl-pdx2`): the per-dataset set with ±2 epochs, + `slb` (sleep bands), + `slp` (scoring-rule
  features), + both, + `stk10` (fs_gen.stack: a second XGBoost on out-of-fold first-stage probabilities of ±10 epochs inside the
  20-epoch sequence; each run saves `stage1_proba.npz`), + all three. Every fold chose all three: κ 0.738 → 0.765, first, above
  every network. [code/fs_stage2.py](code/fs_stage2.py) refits only the second stage over ±50 / ±100 epochs of the recording (model
  `ddtf-gl-pdx2L`; ±100 = L-SeqSleepNet's 200 epochs, reported apart): every fold chose ±100, κ 0.778.
- BCI-IV-2a: round 2 (`mib` narrow bands, `mip` motor-imagery physiology) and round 3 (`--round 3`, model `ddtf-gl-pdx3`: `tcsp`
  time-resolved filter-bank CSP from the new `fbcovt` block; `crop5`, `fs_run.py --crops 5` on `fs_features.py --crops 5` sub-window
  features). Every fold kept the per-dataset set (0.501). Round 4 (`--round 4`, model `ddtf-gl-pdx4`, 2026-12-11): `xdn` (fs_gen.py
  xDAWN on the new `erp` block), `mirror` (`fs_run.py --mirror` on `fs_features.py --mirror` features: left-right mirrored trials,
  hand labels swapped, training only) and `lda` (gl_plus `clf=lda`). Main result (no augmentation, the networks'
  training data): every fold chose `xdn`, 0.528 (p = 0.025), third; with `mirror` allowed every fold chose `xdn` + `mirror`, 0.535,
  reported apart (an augmentation the networks did not get).

The new blocks (`fs_features.py` KINDS3: `slb`, `slp`, `mib`, `mip`, `fbcovt`; sub-windows) were extracted on mcl-server2 and checked
against the existing blocks byte for byte (a recomputed `ratio` block; `--crops 1` of the full window). Numbers:
`tools/folds/improve_rounds.py`; SUMMARY.md "Second and third improvement rounds"; report
[docs/reports/2026-12-10_ddtf-gl-sleep-bci](../../../../docs/reports/2026-12-10_ddtf-gl-sleep-bci).

## Caveats

- The shared set's chain is fixed. The per-dataset search tunes it on top: there the chain adds at most +0.010, so the shared set's
  shortfall against dDTF-GL+ on Mumtaz2016, STEW and Sleep-EDF-78 is mostly the blocks (on Sleep-EDF-78 about half is the chain).
- The per-dataset settings are a search per dataset, as dDTF-GL+ is; BCI-IV-2a chooses on two validation subjects, Mumtaz2016 by a
  tie-break, and MentalArithmetic varies across seeds (SD 0.042 with the tuned chain).
- On Mumtaz2016 the validation AUROC is at least 0.95 for 12 of the 14 blocks (1.000 for `ddtf` and `graph`), so that target barely
  steers the all-target search.
- `wava` is the waveform below ~4 Hz; on motor imagery it may partly carry eye or movement artefacts locked to the cue. Not checked.
- Sleep-EDF-78 κ recomputed from the committed predictions on all test epochs differs from SUMMARY.md's in the fourth decimal
  (dDTF-GL 0.5590 vs. 0.5595), which uses the 20,976 common epochs; the rank grid uses the common epochs for every model.

## Reproducing

```bash
code/reproduce.sh collect    # results/ recomputed from logs/ (compared with results/), the rank grid and Figures A-C; no data
code/reproduce.sh report     # the 2026-11-29 and 2026-11-30 reports and decks from results/, into results_rerun/
code/reproduce.sh train      # the new features, the screen, both searches, the per-dataset search and the final runs (CPU)
```

`collect` needs numpy, scipy and scikit-learn (matplotlib for the figures); every committed value is reproduced (largest difference
3e-16) and every run directory in `logs/` is read; the per-dataset searches are replayed step by step with fs_perds.py's own code
(largest difference 2e-16). `report` rebuilds both reports and decks identical, part for part, to the files in `docs/reports/ddtf-gl`.

## Layout

`results/screen.json` (every block's validation score), `greedy_mi.json` and `greedy_all.json` (each step's candidates and scores),
`val_extra.json` (the union of the two sets), `finals.json` (the sets run on seeds 0–4), `report.json` (their test scores, Δ and p
against dDTF-GL and dDTF-GL+), `baselines.json` (dDTF-GL, dDTF-GL+ from the pipeline experiments' committed runs),
`sleepedf_common.json` (Sleep-EDF-78 κ on the common test epochs), `ranking.json` / `ranking.txt` (the rank grid),
`perds_<target>.json` (each per-dataset search: every step's candidates, scores and log losses, the chain stages),
`ranking_perds.json` / `ranking_perds.txt` (the rank grid with the per-dataset rows), `cv.json` / `cv.txt` (the subject K-fold ranking),
`results.txt`, `figures/`; `logs/<target>/cv/<target>__kfold__fold<NNN>__<model>__s<seed>/` (the K-fold runs, collect.py's names); `logs/<target>/{search,final}/<config id>__fold<k>__s<seed>/` (`metrics.json`, `test_preds.npz` with the validation and
test predictions, `log.txt`), `logs/stages/` (the feature extraction and search logs; `perds.log` and `perds_first_start.log` for the
per-dataset search).

## Run configuration and provenance

CPU only: mcl-server (2× Xeon E5-2620 v3, shared), 3 threads per run, 2–6 runs at a time; Python env `ddtf-gl` (`../../env`;
scikit-learn 1.9.1, XGBoost 3.4.2, numpy 2.4.6, PyWavelets 1.8.0). Features in `$FS_WORK/features/<dataset>/<block>` (15 GB, not
committed); dDTF-GL+'s blocks read from the feature-tuning caches (`$GL_WORK`). The code ran from a copy of `methods/ddtf-gl/code`
identical to the working tree of 2026-11-29 (`gl_plus.py`, `protocols.py`); with LNT as the only projection the subject groups that
changed there are not used. Runs: 2026-11-28 19:33 to 11-29 16:47 (UTC) in `~/gl-feature-search` on mcl-server; 162 run-hours in
total (search 123, final runs 40).

Per-dataset search: 2026-11-29 23:24 to 11-30 23:47 (UTC), code identical to `4f266019` (`methods/ddtf-gl/code`,
`tools/folds/subjects.py`, whose subject rule the stacked LDA / SVM projections use). The first start was stopped at 11-30 15:15:
the shared server had run out of memory (another user's processes held 383 of 503 GB) and its runs had been swapping for 15 hours.
It restarted with a memory guard (`FS_MEM_MARGIN_GB=24`: a run starts only when its estimate, fs_common.est_gb, plus 24 GB is free;
4 runs at a time plus 1 for SEED); finished runs were kept. Subject K-fold runs: 2026-12-02 07:20 to 13:35 (UTC), the same code
plus fs_cv.py, 4 runs at a time with the memory guard.
