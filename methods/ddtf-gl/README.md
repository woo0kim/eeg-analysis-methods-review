# dDTF-GL

> Q. Cao, H. Li, C.-C. J. Kuo, *A New Method for Mental Workload Classification with EEG Connectivity Maps*, University of Southern
> California, manuscript (the PDF we received is named *Efficient and green mental workload classification using EEG connectivity
> maps*; not yet published, SHA-256 a58c7fc7…).

A "green learning" pipeline without a neural network: each EEG window becomes directed-connectivity maps (dDTF, the direct
Directed Transfer Function) in five bands, flattened into one vector; a two-stage selection keeps the most discriminant entries
(the Discriminant Feature Test, DFT, then the gain importance of an auxiliary XGBoost, AXB); the Least-squares Normal Transform
(LNT) adds a few supervised linear projections; an XGBoost classifies. The paper evaluates only STEW (rest vs. SIMKAP multitasking):
0.898 accuracy subject-dependent and 0.766 subject-independent, ahead of six deep networks it trains on the same dDTF maps.

- **Authors' code:** `mwl_gl_si7_txt_bundle.zip`, shared with us on 2026-11-10 (SHA-256 cd995bec…); every file carries an extra
  `.txt`. It has no license and is not public, so it is not committed: `./setup_upstream.sh <zip>` unpacks it into the git-ignored
  `upstream/`. **The bundle is not the paper's method.** Its script `mwl_gl_si7.py` computes DWT statistics, not dDTF, and its
  README says "No auxiliary branch, band-aware preprocessing, or mRMR in this version" and that the parameters "have NOT been
  verified against the historical 76%+ run". It does hold the DFT, LNT and XGBoost stages (`lib/`, `lnt_generate.py`,
  `run_groupwise_lnt`, `build_xgb`) with their settings, which the paper does not give.
- **The maps' source:** the paper computes dDTF "following [4]", Safari et al. 2024, whose repository
  ([safari-mohammadreza/MWL_MachineLearning](https://github.com/safari-mohammadreza/MWL_MachineLearning), commit `604d243`) releases the
  SIFT/MATLAB **maps** of STEW's 6-s windows but not the code that made them (its README: "by SIFT toolbox in Matlab"). On STEW in the
  paper's protocol dDTF-GL runs on those released maps (`safari-gl`; [code/safari_maps.py](code/safari_maps.py) reads their pickles with an
  unpickler restricted to numpy arrays). For every other dataset the maps come from our generator ([code/ddtf.py](code/ddtf.py), numpy),
  whose settings were calibrated on Safari et al.'s maps ([code/calibrate_safari.py](code/calibrate_safari.py), below).
- **Our implementation** ([code/](code)): the map generator, the AXB stage, and the chain around the bundle's own functions, which are
  imported unchanged ([code/gl.py](code/gl.py)). `code/check_equivalence.py` checks the wrappers against the bundle (identical DFT losses and
  selection; LNT rows equal to 6e-8; deterministic runs).
- **braindecode:** not applicable (no network).

## Experiments

**Protocol (since 2026-11-29): subject K-fold cross-validation**, with leave one subject out alongside: every model on the same pinned subject folds ([tools/folds](../../tools/folds)); results in [subject-cv](experiments/subject-cv) and [SUMMARY.md](../../SUMMARY.md) Section 2. The fixed-split experiments below remain for comparison.

**Scope (since 2026-11-19): subject-independent protocols only.** The subject-dependent experiments below are kept, but their numbers are no longer reported in SUMMARY.md, RESULTS.md or the reports: the subject-dependent settings (SD, SD with blocks held out) of [stew-paper-protocol](experiments/stew-paper-protocol) (its subject-independent setting stays in scope), and the SEED / SEED-V trial-split runs (every subject in training and test) of [seed-cbramod-pipeline](experiments/seed-cbramod-pipeline).

| Experiment | Question | Finding |
|---|---|---|
| [subject-cv](experiments/subject-cv) | Every model on the same pinned subject folds of all 8 datasets: subject K-fold (the protocol since 2026-11-29) and leave one subject out | DDTF-GL+ is first on STEW rest vs. task (0.819, level with LaBraM-Base, p = 0.86), SEED (0.541, level with LaBraM-Base, p = 0.52) and SEED-V (0.287, every model near chance); second on Mumtaz2016 and third on MentalArithmetic and STEW's 3 levels, level with the best on each (p ≥ 0.36); fifth on Sleep-EDF-78; eighth on both motor-imagery datasets. dDTF-GL itself is first on Mumtaz2016 (0.871) and last on motor imagery and Sleep-EDF-78. Neither score depends much on the protocol (K-fold, LOSO and the fixed splits within ±0.05, except Mumtaz2016, where every model is lower across folds than on the fixed split). |
| [stew-paper-protocol](experiments/stew-paper-protocol) | Do the paper's STEW numbers reproduce, in its own windows and settings? How do the repository's networks do there? What does the authors' bundle give? | On Safari et al.'s released maps the subject-independent result reproduces exactly (0.774, SD over subjects 0.147, vs. 0.766 ± 0.148); the GPU variant gives the same (0.773; the paper's GPU row 0.765). In the same setting LaBraM-Base, CBraMod, DGCNN and EEG Conformer score higher (0.863–0.784), and dDTF-GL+ (STEW rest vs. task's tuned configuration) 0.863; EEGNet on raw EEG matches the paper's (0.665 vs. 0.683). The bundle (DWT, no AXB) scores 0.845, 0.048 of it from content below 0.3 Hz; the 14 channel means alone reach 0.703. |
| [stew-cbramod-pipeline](experiments/stew-cbramod-pipeline) | dDTF-GL against every other model, on STEW's shared windows and folds; what do the maps' settings, dDTF and AXB add? | 0.740 on rest vs. task, level with EEG Conformer, below DGCNN (0.775) and the foundation models; 0.519 on 3 levels (dDTF-GL+: 0.819, level with LaBraM-Base; 0.564). The calibrated maps score 0.023 below our first settings; AXB adds nothing; the bundle's DWT statistics beat the dDTF maps by 0.037. |
| [cbramod-splits](experiments/cbramod-splits) | CBraMod's four public datasets, on its samples and splits | Near chance on motor imagery (0.33 on both; chance 0.25), the weakest model there; 0.919 on Mumtaz2016, above both foundation models and below DGCNN; 0.583 on MentalArithmetic, level with CBraMod and EEGNet. Our first map settings did better on the last two (0.943, 0.633). dDTF-GL+: 0.710 on MentalArithmetic (first of nine), 0.490 on PhysioNet-MI, 0.921 and 0.335 unchanged. |
| [sleepedf-cbramod-pipeline](experiments/sleepedf-cbramod-pipeline) | Sleep-EDF-78, the shared split and common test set | The weakest model: κ 0.560 (EEGNet 0.682, LaBraM-Base 0.773). Two channels give 20 dDTF values, of which the classifier sees 7; each epoch is classified alone, without the sequence head the other models use. dDTF-GL+ (band power added, stacked LDA / SVM scores): κ 0.721, above EEGNet and EEG Conformer. |
| [seed-cbramod-pipeline](experiments/seed-cbramod-pipeline) | SEED and SEED-V, subject split (the trial split is out of scope) | SEED 0.524, level with DGCNN and EEGNet, below EEG Conformer and the foundation models (LaBraM-Base 0.582); SEED-V at chance across subjects like every model. 19,220 features per 1-s sample. dDTF-GL+ (band power only): SEED 0.547, second of nine. |
| [feature-search](experiments/feature-search) | Do other features (wavelet, band-power ratio, statistical, coherence: ten new blocks) help dDTF-GL, above all on motor imagery; does one feature set work across datasets; and what do blocks and chain chosen per dataset add? Validation-only selection on the fixed splits | One shared set, `wav+wava+asym+statt`, with one configuration: above dDTF-GL+ on both motor-imagery datasets (PhysioNet-MI 0.620, level with CBraMod; BCI-IV-2a 0.374), level on MentalArithmetic and SEED, within 0.02 below on the other three. Chosen per dataset (each dataset's own greedy search over the 14 blocks, then dDTF-GL+'s chain stages): above dDTF-GL+ on 6 of 7 (level on Mumtaz2016), first of all models on STEW (0.874, `wav+coh`) and MentalArithmetic (0.771), 0.517 on BCI-IV-2a (level with EEGNet); best mean rank of all models over the seven settings (3.3; LaBraM-Base 5.1). The blocks do the work; the chain adds at most 0.010. |
| [feature-tuning](experiments/feature-tuning) | How far does dDTF-GL get when its features (dDTF maps, graph summaries, band power), feature counts (DFT, AXB), projection features (LNT, LDA, linear / RBF SVM) and XGBoost are chosen per dataset on validation data (dDTF-GL+)? | Higher on 8 of 10 targets, by up to 0.16: first on STEW rest vs. task (0.819, level with LaBraM-Base) and MentalArithmetic (0.710), second on SEED (0.547), κ 0.721 on Sleep-EDF. Band power does most of it; the maps stay only on Mumtaz2016 and BCI-IV-2a. Unchanged on Mumtaz2016 (validation AUROC saturates) and BCI-IV-2a; SEED-V at chance. |

## The method as run here

| Stage | Paper | Here | Source |
|---|---|---|---|
| Windows | 6 s, 4-s step (STEW) | the paper's on STEW ([stew-paper-protocol](experiments/stew-paper-protocol)); elsewhere each shared pipeline's samples (4-s STEW windows, CBraMod's 4–5-s trials, SEED's 1-s samples, Sleep-EDF's 30-s epochs) | – |
| Connectivity | dDTF per window in δ, θ, α, β, γ, "following the standard extraction strategy used in [4]" (Safari et al., Sci. Rep. 14:9153, 2024: SIFT, MVAR order by AIC, bands 2–4, 4–8, 8–13, 13–32, 32–50 Hz, band average) | STEW, the paper's protocol: Safari et al.'s released maps. Elsewhere our generator with the calibrated settings: monopolar montages re-referenced to their average (Safari et al.'s preprocessing; not Sleep-EDF's bipolar pair; BCI-IV-2a and PhysioNet-MI come average-referenced), each channel z-scored over the window, MVAR by least squares, order by AIC (below), value √(F²ᵢⱼ(f) · \|Cᵢⱼ(f)\|) (full-frequency DTF times the partial-coherence magnitude, Korzeniewska et al. 2003) on a 1-Hz grid from 1 Hz to Nyquist, mean over each band's bins; all C × C entries | Safari et al.'s maps; our `code/ddtf.py` |
| Fusion | band maps concatenated | 5 · C² features (STEW 980, SEED 19,220) | ours |
| Standardisation | – | StandardScaler fitted on the training samples | bundle |
| DFT | rank, keep "a subset of high-ranking features" | `feature_selection(FStype='DFT_entropy', B=32)`, keep 50% | bundle (`fs_thrs` 0.5, `fs_B` 32) |
| AXB | XGBoost importance "used to select features further"; no rule given | XGBoost with the classifier's settings on the DFT set; keep the features with positive gain, at most half of the DFT set, in DFT order | ours |
| LNT | LNT features concatenated with the selected ones | `run_groupwise_lnt`: groups of 8, 2 components requested (1 for 2 classes), concatenated | bundle |
| Classifier | XGBoost | `build_xgb`: 500 trees, depth 3, learning rate 0.1, subsample 0.8, colsample 0.8, `random_state` = seed | bundle |
| CPU / GPU | "Our Method (CPU)" (headline) and "(GPU)" | CPU everywhere; the GPU variant (`safari-gl-gpu`: AXB and classifier with `device='cuda'`, XGBoost 3.4.2's CUDA build, `env/environment_gpu.yml`) in the paper's STEW settings | ours |

**MVAR order.** Fitted by least squares on one short window, ln det Σ falls without bound as the regressors per equation (C · p)
approach the samples (T − p), so the AIC's global minimum drifts to the largest order tried. On STEW's 4-s windows the mean AIC has a
real minimum at p = 8 and then collapses towards p = 34. The order is therefore searched over p ≤ T / (3C + 1) (at least three
samples per regressor, at most 20), each window's first local AIC minimum is taken, and the median over 300 training windows (no
labels) is used for the whole dataset:

| Dataset | Channels × samples (Hz) | Orders searched | Order | Note |
|---|---|---|---|---|
| STEW, 4-s windows | 14 × 512 (128) | 1–11 | 8 | 254 of 300 windows at 7–8 |
| STEW, 6-s windows | 14 × 768 (128) | 1–17 | 8 | |
| BCI-IV-2a | 21 × 800 (200) | 1–12 | 12 | AIC still falling at the cap; one of 22 channels dropped (average reference) |
| PhysioNet-MI | 63 × 800 (200) | 1–4 | 4 | still falling at the cap; one of 64 channels dropped (average reference) |
| Mumtaz2016 | 19 × 1000 (200) | 1–17 | 17 | still falling at the cap |
| MentalArithmetic | 20 × 1000 (200) | 1–16 | 16 | still falling at the cap |
| Sleep-EDF | 2 × 6000 (200) | 1–20 | 9 | |
| SEED, SEED-V | 62 × 200 (200) | 1 | 1 | a 1-s window allows no more |

**Calibration on Safari et al.'s maps.** Their SIFT settings are not published beyond "AIC" and the bands, so our generator was run on the same
300 STEW windows under 672 combinations of the settings SIFT leaves open or defines differently (MVAR order; per-window scaling; average
reference; full-frequency vs. per-frequency DTF normalisation; partial coherence squared or not; frequency grid; band mean or sum; square
root) and compared with their maps (`../experiments/stew-paper-protocol/results/calibration_safari.txt`):

| Settings | Off-diagonal pattern r (median over windows) | Self-flow r | Mean value, ours / theirs |
|---|---|---|---|
| our first settings (no re-reference, F² · C²) | 0.129 | 0.418 | 0.02 |
| calibrated: average reference, √(F² · \|C\|) | **0.367** | 0.484 | 0.70 |

The order barely matters (0.36–0.37 for p = 6–15). The remaining disagreement is not recoverable from the publications (artifact
subspace reconstruction, line-noise removal, SIFT's MVAR estimator and windowing). Results with the first settings are kept as an
ablation (`ddtf-gl-v0`) in every experiment.

**Average reference.** CBraMod's BCI-IV-2a and PhysioNet-MI samples are average-referenced (the channels sum to zero), so their
rank is C − 1 and the MVAR residual covariance is singular. The last channel is dropped before the maps are computed; it is minus
the sum of the others, so nothing is lost.

## Issues found

| Type | Finding |
|---|---|
| Map source | The paper's maps follow Safari et al., whose repository releases their SIFT maps of STEW but not the code; on those maps the paper's subject-independent number reproduces exactly and its subject-dependent number does not (−0.026). Their notebook averages window pairs across subject boundaries (`n_avg = 2`) |
| Claim of the best result | In the paper's own settings, on identical windows and splits, LaBraM-Base, CBraMod, DGCNN and EEG Conformer score above dDTF-GL; the paper's baselines are weaker networks, and its raw-EEG EEGNet reproduces ([stew-paper-protocol](experiments/stew-paper-protocol)) |
| Released code vs. paper | The bundle is a different method: DWT statistics of the raw signal instead of dDTF maps, and no AXB. It scores 0.845 subject-independent, above the paper's 0.766; its README says its parameters were not checked against the "historical 76%+ run" |
| Signal | The bundle reads STEW's raw values, DC offset (about 4,300 µV) and slow drift included. The 14 channel means of a window alone classify rest vs. task at 0.703 on unseen subjects; high-passing at 0.3 Hz costs the bundle 0.048 ([stew-paper-protocol](experiments/stew-paper-protocol)) |
| Protocol | Neither setting's split is described. The SD number matches pooled 7-fold cross-validation, which puts windows sharing 2 s of signal on both sides (+0.018 here over holding out whole blocks, which also matches it); the SI ± (0.148) is a spread over subjects, not over folds |
| Baseline numbers | "Safari's" row in Table 3 (0.895 ± 0.014) is Safari et al.'s own published 89.53 ± 1.36%, obtained with their preprocessing, their feature selection and an unstated split, not a run "under the same dDTF input setting" |
| Unspecified settings | MVAR order and estimator, frequency grid, AXB selection rule, DFT fraction, LNT and XGBoost hyperparameters (the last three are in the bundle) |
| Efficiency claims | Section 4.2 announces a comparison of FLOPs, model size and carbon per inference; no table or number in the manuscript reports it |
| Ablation | On STEW's shared windows AXB changes nothing (±0.008) and dDTF maps are 0.037 worse than the bundle's DWT statistics ([stew-cbramod-pipeline](experiments/stew-cbramod-pipeline)) |

## License

Our code here has no license chosen yet, as the rest of this repository. The authors' bundle carries no license and is not
redistributed.
