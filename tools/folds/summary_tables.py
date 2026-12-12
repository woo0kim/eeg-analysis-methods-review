"""Markdown tables of the subject K-fold (main protocol since 2026-11-29) and LOSO results, for SUMMARY.md, README.md and the reports.

Reads collect.py's output (results.json, runs.json) and fixed_split.json (the earlier fixed-split scores), and prints, or writes into
every `<!-- folds:NAME -->` ... `<!-- /folds:NAME -->` block of the given files:

  overview     one row per model, one column per dataset: K-fold score and rank
  by-dataset   per dataset: every model ranked by its K-fold score (mean over seeds of the score pooled over folds, ± SD over seeds),
               Wilcoxon p against the best, its LOSO score and rank, and its fixed-split score
  ddtf         dDTF-GL and dDTF-GL+ under K-fold, LOSO and the fixed splits, with their ranks
  ranks        the K-fold rank grid, models grouped by input and pre-training
  status       which runs are still missing
ᵃ marks a score over fewer seeds than the protocol's (K-fold: seeds 0–2, Sleep-EDF-78 seed 0, STEW seeds 0–4; LOSO: seed 0).
Headline metric: balanced accuracy, except Sleep-EDF-78 (kappa) and STEW (accuracy). Tests: Wilcoxon signed-rank, two-sided, over the
(seed, fold) runs both models have (K-fold) or over subjects (LOSO); none for fewer than 6 pairs. L-SeqSleepNet on STEW is off-label
(30-s windows) and not ranked.

usage: python summary_tables.py <collect out dir> [--write FILE ...]
"""
import json
import os
import re
import sys

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS = ['BCIC-IV-2a', 'PhysioNet-MI', 'Mumtaz2016', 'MentalArithmetic', 'SleepEDF', 'SEED', 'SEED-V', 'STEW-rest', 'STEW-rating3']
DLABEL = {'BCIC-IV-2a': 'BCI-IV-2a', 'PhysioNet-MI': 'PhysioNet-MI', 'Mumtaz2016': 'Mumtaz2016', 'MentalArithmetic': 'MentalArithmetic',
          'SleepEDF': 'Sleep-EDF-78', 'SEED': 'SEED', 'SEED-V': 'SEED-V (chance 0.20)', 'STEW-rest': 'STEW rest vs. task',
          'STEW-rating3': 'STEW 3 levels'}
SHORT = {'BCIC-IV-2a': 'BCI-IV-2a', 'PhysioNet-MI': 'PhysioNet-MI', 'Mumtaz2016': 'Mumtaz2016', 'MentalArithmetic': 'MentalArithmetic',
         'SleepEDF': 'Sleep-EDF-78', 'SEED': 'SEED', 'SEED-V': 'SEED-V', 'STEW-rest': 'STEW 2-class', 'STEW-rating3': 'STEW 3-level'}
MODELS = ['labram', 'cbramod', 'eegnet', 'conformer', 'bd-atcnet', 'bd-deepsleepnet', 'lseqsleepnet', 'dgcnn', 'ddtf-gl', 'ddtf-gl-plus',
          'ddtf-gl-shared', 'ddtf-gl-pd', 'ddtf-gl-mi', 'ddtf-gl-pdx']
MLABEL = {'eegnet': 'EEGNet', 'conformer': 'EEG Conformer', 'bd-atcnet': 'ATCNet (bd)', 'bd-deepsleepnet': 'DeepSleepNet (bd)', 'dgcnn': 'DGCNN',
          'labram': 'LaBraM-Base', 'cbramod': 'CBraMod', 'lseqsleepnet': 'L-SeqSleepNet', 'ddtf-gl': 'dDTF-GL', 'ddtf-gl-plus': 'dDTF-GL+',
          'ddtf-gl-shared': 'dDTF-GL shared set', 'ddtf-gl-pd': 'dDTF-GL per-dataset set', 'ddtf-gl-mi': 'dDTF-GL motor-imagery set',
          'ddtf-gl-nested': 'dDTF-GL+ per dataset, nested', 'ddtf-gl-nested-g0': 'dDTF-GL+ per dataset, nested, no threshold',
          'ddtf-gl-nested-all': 'dDTF-GL+ all blocks, nested', 'ddtf-gl-pdx': 'dDTF-GL per-dataset set, extended',
          'ddtf-gl-pdx2': 'dDTF-GL per-dataset set, round 2', 'ddtf-gl-pdx2-tv': 'dDTF-GL per-dataset set, round 2 (train + val)',
          'ddtf-gl-pdx2L': 'dDTF-GL per-dataset set, round 2, 200-epoch context',
          'ddtf-gl-pdx2L-tv': 'dDTF-GL per-dataset set, round 2, 200-epoch context (train + val)',
          'ddtf-gl-pdx3': 'dDTF-GL per-dataset set, round 3', 'ddtf-gl-pdx4': 'dDTF-GL per-dataset set, round 4',
          'ddtf-gl-pdx4-tv': 'dDTF-GL per-dataset set, round 4 (train + val)', 'ddtf-gl-pd-tv': 'dDTF-GL per-dataset set (train + val)',
          'ddtf-gl-pdx-tv': 'dDTF-GL per-dataset set, extended (train + val)', 'ddtf-gl-shared-tv': 'dDTF-GL shared set (train + val)',
          'ddtf-gl-nested-cheap': 'dDTF-GL+ per dataset, nested, cost-aware',
          'ddtf-gl-nested-cheap-tight': 'dDTF-GL+ per dataset, nested, cost-aware (tight)'}
GROUP = {'labram': 'Foundation', 'cbramod': '', 'eegnet': 'Small, raw input', 'conformer': '', 'bd-atcnet': '', 'bd-deepsleepnet': 'Sleep',
         'lseqsleepnet': '', 'dgcnn': 'Spectral input', 'ddtf-gl': '', 'ddtf-gl-plus': 'Tuned here', 'ddtf-gl-shared': '', 'ddtf-gl-pd': '',
         'ddtf-gl-mi': '', 'ddtf-gl-pdx': ''}
DDTF = ('ddtf-gl', 'ddtf-gl-plus', 'ddtf-gl-shared', 'ddtf-gl-pd', 'ddtf-gl-mi', 'ddtf-gl-pdx')
PDX = ('BCIC-IV-2a', 'PhysioNet-MI', 'MentalArithmetic', 'SleepEDF')     # where the extension runs (the per-dataset set ranked 3rd or lower)
CAND = {'base': 'per-dataset set alone', 'ts': '+ tangent space', 'csp': '+ CSP', 'ts+csp': '+ tangent space + CSP', 'wpli': '+ wPLI',
        'ent': '+ entropy / fractal', 'ts+csp+wpli+ent': '+ all four', 'ctx1': '+ context ±1', 'ctx2': '+ context ±2',
        'hmm': '+ HMM smoothing', 'ctx2+hmm': '+ context ±2 + HMM', 'ent+ctx2+hmm': '+ entropy + context ±2 + HMM'}
# ddtf-gl-shared / ddtf-gl-pd: the dDTF-GL chain on the feature search's blocks (methods/ddtf-gl/experiments/feature-search, runs in its
# logs/<target>/cv): one set for every dataset, and each dataset's own blocks and chain (SEED-V and STEW 3 levels searched 2026-12-04);
# ddtf-gl-mi: its motor imagery set (wava+rtime+asym), run on every dataset.


# ---- what each dDTF-GL variant is (rendered in SUMMARY.md, the method READMEs, the reports and the decks) ----
CHAIN_PAPER = 'standardise → DFT selection keeps 50% → AXB → LNT projection features → XGBoost (depth 3, 500 trees, lr 0.1)'
CHAIN_FIXED = 'standardise → all features (no DFT selection, no AXB) → LNT → XGBoost (depth 3, 500 trees, lr 0.1)'
CHAIN_TUNED = ('tuned per dataset in three stages: projection features (LNT, LDA, linear / RBF SVM), feature counts (DFT 10–100%, '
               'AXB on / off), XGBoost (depth, trees, learning rate)')
POOL14 = ('dDTF-GL+\'s 4 blocks and 10 new ones: wavelet sub-band energy (wav) and per segment (wavt), the slow waveform below ~4 Hz '
          '(wava), band-power ratios (ratio), 1-s band power relative to the window (rtime), left–right asymmetry (asym), statistics '
          '(stat) and per 1-s segment (statt), coherence (coh), imaginary coherency (icoh)')
VARIANTS = [
    dict(model='ddtf-gl', source='the paper (Cao, Li & Kuo), our implementation (methods/ddtf-gl/code/gl.py)',
         blocks='dDTF connectivity maps: 5 bands × C × C per window', choose='none: the paper\'s', chain=CHAIN_PAPER,
         on='nothing is chosen', kfold='the same configuration on every dataset and fold'),
    dict(model='ddtf-gl-plus', source='feature-tuning (2026-11-20)',
         blocks='its 4 blocks: dDTF maps; their graph summaries (out- / in-strength, net and self flow); band power over the window; band '
                'power per 1-s segment', choose='per dataset: the best of 6 preset combinations of the 4 blocks', chain=CHAIN_TUNED,
         on='the fixed splits\' validation subjects of that dataset',
         kfold='the fixed-split choice, run unchanged in every fold (some fixed-split validation subjects are K-fold test subjects)'),
    dict(model='ddtf-gl-shared', source='feature-search (2026-11-29)', blocks='from 14 (' + POOL14 + '): wav + wava + asym + statt',
         choose='one set for every dataset: greedy forward selection on the mean validation score over seven datasets',
         chain=CHAIN_FIXED, on='the fixed splits\' validation subjects of seven datasets',
         kfold='the same configuration on every dataset and fold'),
    dict(model='ddtf-gl-pd', source='feature-search (2026-11-30): dDTF-GL+\'s per-dataset tuning, extended to the 14 blocks',
         blocks='from the same 14; 1–3 per dataset (e.g. STEW 2-class wav + coh, SEED wav + stat, BCI-IV-2a wava + rtime + asym)',
         choose='per dataset: greedy forward selection (a block is added while it raises the validation score by ≥ 0.005)',
         chain=CHAIN_TUNED, on='the fixed splits\' validation subjects of that dataset',
         kfold='the fixed-split choice, run unchanged in every fold (SEED-V and STEW 3-level: searched 2026-12-04 on their fixed splits)'),
    dict(model='ddtf-gl-mi', source='feature-search (2026-11-29)', blocks='wava + rtime + asym',
         choose='greedy forward selection on the two motor-imagery datasets\' validation scores', chain=CHAIN_FIXED,
         on='the fixed splits\' validation subjects of BCI-IV-2a and PhysioNet-MI', kfold='the same configuration on every dataset and fold'),
    dict(model='ddtf-gl-nested', source='feature-search, nested (2026-12-04)', blocks='from the same 14',
         choose='per dataset and per K-fold fold: the per-dataset set\'s greedy search and chain stages, scored by 3-fold cross-validation '
                'over the fold\'s own training and validation subjects', chain=CHAIN_TUNED + ', inside each fold',
         on='only the fold\'s non-test subjects', kfold='a configuration of its own in every fold; no test subject is used to choose'),
    dict(model='ddtf-gl-nested-g0', source='feature-search, nested (2026-12-04)', blocks='from the same 14',
         choose='as the nested variant, but blocks are added while they raise the inner score at all (no 0.005 threshold; up to 7 blocks)',
         chain=CHAIN_TUNED + ', inside each fold', on='only the fold\'s non-test subjects',
         kfold='a configuration of its own in every fold; tests whether more blocks help'),
    dict(model='ddtf-gl-nested-all', source='feature-search, nested (2026-12-04)', blocks='every block the dataset has (up to 14)',
         choose='no block selection; the chain stages (including how many individual features DFT keeps) are tuned inside each fold',
         chain=CHAIN_TUNED + ', inside each fold', on='only the fold\'s non-test subjects',
         kfold='a chain of its own in every fold; tests whether all features beat a selection'),
    dict(model='ddtf-gl-nested-cheap', source='feature-search, nested (2026-12-06)', blocks='from the same 14',
         choose='inside each fold, the nested search\'s own choice replaced by the configuration it scored with the fewest FLOPs whose '
                'inner score is at most 0.002 below that choice\'s (never more FLOPs than the nested choice)',
         chain=CHAIN_TUNED + ', inside each fold', on='only the fold\'s non-test subjects',
         kfold='its own choice in every fold; tests whether a cheaper configuration keeps the rank'),
    dict(model='ddtf-gl-nested-cheap-tight', source='feature-search, nested (2026-12-06)', blocks='from the same 14',
         choose='as the cost-aware variant, with no inner score given up (tolerance 0)', chain=CHAIN_TUNED + ', inside each fold',
         on='only the fold\'s non-test subjects', kfold='its own choice in every fold'),
    dict(model='ddtf-gl-pdx', source='feature-search, extension (2026-12-04)',
         blocks='the per-dataset set\'s, plus at most: raw entropy / fractal / 1/f numbers per channel (ent) and phase coupling of every '
                'channel pair (wpli); generated tangent-space and CSP features of the band covariances (fitted on the fold\'s training '
                'subjects); Sleep-EDF-78: the neighbouring epochs inside the 20-epoch sequence the networks see, and HMM smoothing',
         choose='one of 7 candidates fixed in advance (the per-dataset set alone or with these additions), per fold, by 3-fold inner '
                'cross-validation', chain=CHAIN_TUNED + ' (the per-dataset set\'s)', on='only the fold\'s non-test subjects',
         kfold='its own choice in every fold; run where the per-dataset set ranked third or lower: BCI-IV-2a, PhysioNet-MI, '
               'MentalArithmetic, Sleep-EDF-78'),
]

SHORTDEF = {    # the same, compact, for the report and deck tables: (feature blocks, how chosen, chain, chosen on, under K-fold)
    'ddtf-gl': ('dDTF maps', 'fixed (the paper\'s)', 'the paper\'s: DFT 50%, AXB, LNT, XGBoost', '–', 'same configuration in every fold'),
    'ddtf-gl-plus': ('4: dDTF maps, graph summaries, band power (window, 1 s)', 'per dataset: best of 6 preset combinations',
                     'tuned per dataset', 'fixed-split validation subjects', 'fixed-split choice in every fold'),
    'ddtf-gl-shared': ('wav + wava + asym + statt, from 14', 'one set for every dataset (greedy over 7 datasets)',
                       'fixed: all features, LNT, XGBoost', 'fixed-split validation subjects', 'same configuration in every fold'),
    'ddtf-gl-pd': ('1–3 of 14, per dataset', 'per dataset: greedy, +0.005 per block', 'tuned per dataset (as dDTF-GL+)',
                   'fixed-split validation subjects', 'fixed-split choice in every fold'),
    'ddtf-gl-mi': ('wava + rtime + asym', 'greedy on the 2 motor-imagery datasets', 'fixed (as the shared set)',
                   'fixed-split validation subjects', 'same configuration in every fold'),
    'ddtf-gl-nested': ('1–3 of 14, per dataset and fold', 'per-dataset search inside each fold (3-fold inner CV)', 'tuned per fold',
                       'the fold\'s non-test subjects only', 'its own choice in every fold'),
    'ddtf-gl-nested-g0': ('any of 14, per dataset and fold', 'as nested, no 0.005 threshold', 'tuned per fold',
                          'the fold\'s non-test subjects only', 'its own choice in every fold'),
    'ddtf-gl-nested-all': ('all 14 (no block selection)', 'none; only the chain is tuned', 'tuned per fold',
                           'the fold\'s non-test subjects only', 'its own chain in every fold'),
    'ddtf-gl-nested-cheap': ('from 14, per dataset and fold', 'fewest FLOPs, inner score ≥ nested choice − 0.002', 'tuned per fold',
                             'the fold\'s non-test subjects only', 'its own choice in every fold'),
    'ddtf-gl-nested-cheap-tight': ('from 14, per dataset and fold', 'fewest FLOPs, inner score ≥ nested choice', 'tuned per fold',
                                   'the fold\'s non-test subjects only', 'its own choice in every fold'),
    'ddtf-gl-pdx': ('per-dataset set + new raw (ent, wpli) / generated (tangent space, CSP; Sleep: context, HMM)',
                    'one of 7 fixed candidates per fold (3-fold inner CV)', 'the per-dataset set\'s', 'the fold\'s non-test subjects only',
                    'its own choice in every fold; 4 datasets'),
}

EXPLAIN = {     # the reading notes of the setting and variant tables (SUMMARY.md, method READMEs, reports, decks)
    'metric': ('Metric (per dataset; every model on a dataset uses the same one)', 'balanced accuracy (the mean recall over classes; chance '
               '= 1 / classes) on BCI-IV-2a, PhysioNet-MI, Mumtaz2016, MentalArithmetic, SEED and SEED-V, as CBraMod\'s benchmark reports '
               'it; Cohen\'s κ on Sleep-EDF-78, the sleep-staging standard, because the sleep stages are very unequal in size and κ '
               'discounts chance agreement; accuracy on STEW, as its pipeline and the dDTF-GL paper report it. Every run also has the other '
               'metrics (RESULTS.md).'),
    'seeds': ('Seeds', '"0–2" means seeds 0, 1 and 2 (each fold trained three times); "0" means seed 0 only (one run per fold). Three '
              'seeds, because K-fold already trains every model K times per seed and the folds are the main repetition; one on '
              'Sleep-EDF-78 (10 folds of up to a day each; its seed-to-seed spread on the fixed split was 0.001–0.005 κ); five on STEW, '
              'whose K-fold runs are the earlier STEW experiments\' runs on the same 7 folds, made with seeds 0–4.'),
    'windows': ('Windows', 'every model, dDTF-GL included, reads the same samples of a dataset: CBraMod\'s trials / windows at 200 Hz '
                '(BCI-IV-2a, PhysioNet-MI, Mumtaz2016, MentalArithmetic), 1-s samples (SEED, SEED-V), 30-s epochs (Sleep-EDF-78), 4-s '
                'windows (STEW; 128 Hz, the foundation models the same windows at 200 Hz). dDTF-GL\'s 6-s STEW windows appear only in its '
                'paper\'s protocol. On Sleep-EDF-78 the networks also see 20 neighbouring epochs (L-SeqSleepNet 200); the dDTF-GL '
                'variants classify each epoch alone.'),
    'strata': ('Strata', 'subjects are dealt into folds so that one property is balanced across folds: Mumtaz2016 by class (each subject is '
               'a patient or a control, so every test fold has both), Sleep-EDF-78 by age (subjects of 25–101 years; sleep changes with '
               'age). "–": no stratification.'),
    'blocks': ('Blocks (feature types)', 'a block is one type of feature, computed the same way for every channel, band or 1-s segment, so '
               'it gives many numbers (features) per EEG window: on BCI-IV-2a\'s 21 channels, band power over the window is 210 numbers, '
               'wavelet energy 378, coherence 1,050, the dDTF maps 2,205. A variant\'s input is its blocks joined together. The choice is '
               'made at two levels: the searches add or drop whole blocks (all of a feature type or none); inside the chain, the DFT step '
               'can then keep only the most discriminant individual numbers (dDTF-GL keeps 50%). '
               'dDTF-GL+ chooses from 4: the dDTF connectivity maps, their graph summaries, band power over the window, and band power per '
               '1-s segment. The feature search\'s pool of 14 adds 10: wav (wavelet sub-band energy), wavt (wavelet energy per segment), '
               'wava (the slow waveform below ~4 Hz), ratio (band-power ratios), rtime (1-s band power relative to the window), asym '
               '(left–right asymmetry), stat (statistics: variance, skewness, kurtosis, Hjorth parameters, line length…), statt '
               '(statistics per 1-s segment), coh (coherence between channel pairs), icoh (imaginary coherency). "1–3 of 14": the '
               'per-dataset search kept one to three blocks per dataset (Mumtaz2016: graph; STEW 2-class: wav + coh; BCI-IV-2a: wava + '
               'rtime + asym).'),
    'nested': ('Nested', 'the per-dataset search (blocks from the 14, then the chain) repeated inside every K-fold fold: the configuration '
               'is chosen by 3-fold cross-validation over that fold\'s training and validation subjects only, then trained on the fold\'s '
               'training subjects and tested on its test subjects. The selection loop sits inside the evaluation loop, so no '
               'configuration is chosen with a subject it is tested on; the other tuned variants were chosen once, on the fixed splits.'),
}


# inference FLOPs per sample (tools/count_flops.py -> tools/flops.json: networks, dDTF-GL, dDTF-GL+; tools/flops_gl.py ->
# tools/flops_gl.json: the feature search's variants, from their K-fold runs)
FLOPS_NAME = {'labram': 'LaBraM-Base', 'cbramod': 'CBraMod', 'eegnet': 'EEGNet', 'conformer': 'EEG Conformer', 'bd-atcnet': 'ATCNet (bd)',
              'bd-deepsleepnet': 'DeepSleepNet (bd)', 'lseqsleepnet': 'L-SeqSleepNet (released)', 'dgcnn': 'DGCNN', 'ddtf-gl': 'dDTF-GL',
              'ddtf-gl-plus': 'dDTF-GL+'}
FLOPS_PIPE = {'BCIC-IV-2a': 'BCI-IV-2a', 'PhysioNet-MI': 'PhysioNet-MI', 'Mumtaz2016': 'Mumtaz2016', 'MentalArithmetic': 'MentalArithmetic',
              'SleepEDF': 'Sleep-EDF-78', 'SEED': 'SEED', 'SEED-V': 'SEED-V', 'STEW-rest': 'STEW', 'STEW-rating3': 'STEW'}


def load_flops():
    """mflops(dataset, model): inference MFLOPs per sample, or None."""
    tools = os.path.normpath(os.path.join(HERE, '..'))
    net = {(r['pipeline'], r['model']): r['gflops'] * 1e3 for r in json.load(open(os.path.join(tools, 'flops.json')))['rows']}
    f = os.path.join(tools, 'flops_gl.json')
    var = {(r['target'], r['model']): r['total_mflops'] for r in json.load(open(f))} if os.path.exists(f) else {}

    def mflops(ds, m):
        return net.get((FLOPS_PIPE[ds], FLOPS_NAME[m])) if m in FLOPS_NAME else var.get((ds, m))
    return mflops


def fmt_mflops(v):
    return '–' if v is None else f'{v:,.0f}' if v >= 100 else f'{v:.1f}' if v >= 1 else f'{v:.2f}'


def flops_grid(models):
    """(header, rows) of MFLOPs per sample: one column per pipeline, STEW's two tasks in one cell where they differ."""
    mf = load_flops()
    cols = [('BCI-IV-2a', ['BCIC-IV-2a']), ('PhysioNet-MI', ['PhysioNet-MI']), ('Mumtaz2016', ['Mumtaz2016']),
            ('MentalArithmetic', ['MentalArithmetic']), ('Sleep-EDF-78', ['SleepEDF']), ('SEED', ['SEED']), ('SEED-V', ['SEED-V']),
            ('STEW (2-class / 3-level)', ['STEW-rest', 'STEW-rating3'])]
    rows = []
    for m in models:
        cells = []
        for _, dss in cols:
            vs = [fmt_mflops(mf(ds, m)) for ds in dss]
            cells.append(vs[0] if len(set(vs)) == 1 else ' / '.join(vs))
        if any(c != '–' for c in cells):
            rows.append([MLABEL[m]] + cells)
    return ['Model'] + [c for c, _ in cols], rows


def cheapest_same_rank(t, ds):
    """The best dDTF-GL variant on ds (best rank alone with the other methods, then score) and the variant with the fewest FLOPs at that
    same rank: (best, cheap) as (rank, n, model, score, mflops, result), or None."""
    mf = load_flops()
    h = head(ds)
    cand = []
    for v in DDTF:
        r = t.res.get((ds, 'kfold', v))
        f = mf(ds, v)
        if na(v, ds) or not r or not r.get('pooled') or f is None:
            continue
        rows = ranked(ds, 'kfold', t.res, alone=v)
        cand.append((rows.index(r) + 1, len(rows), v, r['pooled'][h][0], f, r))
    if not cand:
        return None
    best = min(cand, key=lambda c: (c[0], -c[3]))
    cheap = min((c for c in cand if c[0] == best[0]), key=lambda c: (c[4], -c[3]))
    return best, cheap


# the best dDTF-GL setting per dataset with every other method: features, settings, rank, FLOPs (added 2026-12-07)
BLOCK = {'ddtf': 'dDTF connectivity maps', 'graph': 'graph summaries of the dDTF maps', 'spec': 'band power (window)',
         'spect': 'band power per 1 s', 'wav': 'wavelet sub-band energy', 'wavt': 'wavelet energy per 1 s', 'wava': 'slow waveform < 4 Hz',
         'ratio': 'band-power ratios', 'rtime': '1-s band power relative to the window', 'asym': 'left–right band-power asymmetry',
         'stat': 'statistics (variance, Hjorth, line length, …)', 'statt': 'variance and Hjorth per 1 s', 'coh': 'coherence (channel pairs)',
         'icoh': 'imaginary coherency (channel pairs)', 'ent': 'entropy / fractal / 1/f', 'wpli': 'wPLI (channel pairs)'}
GEN = {'ts': 'tangent space of band covariances', 'csp': 'filter-bank CSP', 'ctx1': 'the ±1 neighbouring epochs',
       'ctx2': 'the ±2 neighbouring epochs', 'hmm': 'HMM smoothing over the sequence'}
PROJ = {'lnt': 'LNT', 'lda': 'LDA', 'svml': 'linear SVM', 'svmr': 'RBF SVM'}
CHOSEN = {'ddtf-gl': 'fixed (the paper\'s settings)', 'ddtf-gl-plus': 'blocks and chain chosen per dataset on the fixed split\'s validation subjects',
          'ddtf-gl-shared': 'one set for every dataset, chosen on the fixed splits\' validation subjects',
          'ddtf-gl-pd': 'blocks and chain chosen per dataset on the fixed split\'s validation subjects',
          'ddtf-gl-mi': 'one set chosen on the motor-imagery datasets\' validation subjects',
          'ddtf-gl-pdx': 'per-dataset set + additions chosen in each fold by inner CV'}
INPUT = {'BCIC-IV-2a': (22, '4-s trial'), 'PhysioNet-MI': (64, '4-s trial'), 'Mumtaz2016': (19, '5-s window'),
         'MentalArithmetic': (20, '5-s window'), 'SleepEDF': (2, '30-s epoch'), 'SEED': (62, '1-s sample'), 'SEED-V': (62, '1-s sample'),
         'STEW-rest': (14, '4-s window'), 'STEW-rating3': (14, '4-s window')}
NETDESC = {'labram': 'raw EEG in 1-s patches per channel; pre-trained (~2,500 h of EEG)', 'cbramod': 'raw EEG in 1-s patches per channel; '
           'pre-trained (TUH EEG)', 'eegnet': 'raw EEG; learned temporal and spatial filters', 'conformer': 'raw EEG; convolution + '
           'self-attention', 'bd-atcnet': 'raw EEG; convolution + attention + temporal convolution', 'bd-deepsleepnet': 'raw EEG; '
           'two-scale CNN', 'lseqsleepnet': 'spectrograms through a learned filterbank', 'dgcnn': 'differential entropy, 5 bands per channel'}
_FS_LOGS = os.path.normpath(os.path.join(HERE, '../../methods/ddtf-gl/experiments/feature-search/logs'))
_CV_RUNS = os.path.normpath(os.path.join(HERE, '../../methods/ddtf-gl/experiments/subject-cv/logs/runs'))


def chain_text(chain):
    c = dict(kv.split('=') for kv in chain.split(';') if '=' in kv)
    dft = float(c.get('dft', 1))
    parts = ['all features' if dft >= 1 else f'DFT keeps {dft:.0%}'] + (['AXB'] if c.get('axb') in ('1', 'True', 'true') else [])
    parts.append(' + '.join(PROJ.get(q, q) for q in c.get('proj', 'lnt').split('+')) + ' features')
    parts.append(f"XGBoost (depth {c.get('depth', 3)}, {c.get('trees', 500)} trees)")
    return ' → '.join(parts)


def variant_setting(ds, m):
    """(features, settings) of dDTF-GL variant m on ds, from its subject K-fold run (fold 0, seed 0)."""
    if m == 'ddtf-gl':
        return BLOCK['ddtf'], 'DFT keeps 50% → AXB → LNT features → XGBoost (depth 3, 500 trees)'
    if m == 'ddtf-gl-plus':
        f = os.path.join(_CV_RUNS, f'{ds}__kfold__fold000__ddtf-gl-plus__s0', 'log.txt')
        mo = re.search(r'feat=([^;]+);(dft=[^;]+;axb=[^;]+;proj=[^;]+;depth=[^;]+;trees=[^;]+;lr=[^;\s]+)', open(f).read()) if os.path.exists(f) else None
        if not mo:
            return '–', '–'
        return ', '.join(BLOCK.get(b, b) for b in mo.group(1).split('+')), chain_text(mo.group(2))
    f = os.path.join(_FS_LOGS, ds, 'cv', f'{ds}__kfold__fold000__{m}__s0', 'metrics.json')
    if not os.path.exists(f):
        return '–', '–'
    x = json.load(open(f))
    feats = ', '.join(BLOCK.get(b, b) for b in x['feat'].split('+'))
    gens = [g for g in (x.get('gen') or '').split(',') if g]
    if gens:
        feats += '; + ' + ', '.join(GEN.get(g, g) for g in gens)
    if m == 'ddtf-gl-pdx':
        feats += ' (fold 0\'s choice)'
    return feats, chain_text(x['chain'])


def method_input(ds, m):
    C, w = INPUT[ds]
    seq = '; 200-epoch sequences' if m == 'lseqsleepnet' else '; 20-epoch sequences' if ds == 'SleepEDF' else ''
    hz = '200 Hz' if not ds.startswith('STEW') or m in ('labram', 'cbramod') else '128 Hz'
    return f'{NETDESC[m]}; {C} channels × {w} at {hz}{seq}'


def setting_line(ds):
    d = json.load(open(os.path.join(HERE, ('STEW' if ds.startswith('STEW') else ds) + '.json')))
    f = d['kfold'][{'STEW-rest': 'rest-task', 'STEW-rating3': 'rating3'}[ds]] if ds.startswith('STEW') else d['kfold']
    n = len({x for fo in f for x in fo['test']})
    seeds = '0' if ds == 'SleepEDF' else '0–4' if ds.startswith('STEW') else '0–2'
    strata = {'Mumtaz2016': ', stratified by class', 'SleepEDF': ', stratified by age'}.get(ds, '')
    metric = dict(balanced_acc='balanced accuracy', kappa='κ').get(head(ds), head(ds))
    C, w = INPUT[ds]
    return (f'subject K-fold, K = {len(f)} over {n} subjects (fold 0: {len(f[0]["train"])} train / {len(f[0]["val"])} validation / '
            f'{len(f[0]["test"])} test){strata}; seeds {seeds}; score: {metric}, pooled over the folds, mean over seeds; samples: {w}, '
            f'{C} channels')


def best_setting(t, ds):
    """The best dDTF-GL setting on ds (best rank alone with the other methods; equal rank: fewer FLOPs) and every other method:
    (setting line, rows) with rows (rank, n, model, features, settings, score, mflops, is_ddtf), best first."""
    bc = cheapest_same_rank(t, ds)
    if bc is None:
        return None
    _, (rk, n, v, sc, mf_v, r) = bc
    mf = load_flops()
    h = head(ds)
    rows = ranked(ds, 'kfold', t.res, alone=v)
    out = []
    for i, x in enumerate(rows):
        m = x['model']
        if m == v:
            feats, sets = variant_setting(ds, m)
            out.append((i + 1, len(rows), m, feats, f'{sets}; {CHOSEN.get(m, "")}', x['pooled'][h][0], mf_v, True))
        else:
            out.append((i + 1, len(rows), m, method_input(ds, m), 'its pipeline\'s recipe; best validation epoch',
                        x['pooled'][h][0], mf(ds, m), False))
    return setting_line(ds), out


# the feature pool of the dDTF-GL variants (added 2026-12-07): every feature, what it is, in- / cross-channel, raw / generated, size, use
# (code, name, what it is, channels, kind, time scale, size formula, BCI-IV-2a size, STEW size, pool)
FEATURES = [
    ('ddtf', 'dDTF connectivity maps', 'direct directed transfer function: an MVAR model fitted to the window (order by AIC), the transfer '
     'function times the partial coherence, averaged over each of 5 bands (2–4, 4–8, 8–13, 13–32, 32–50 Hz)', 'cross-channel, directed (every '
     'ordered pair)', 'raw', 'window', '5 C²', '2,205', '980', 'dDTF-GL (the paper)'),
    ('graph', 'graph summaries of the dDTF maps', 'per channel and band: out-strength, in-strength, net flow, self-flow of the dDTF maps',
     'cross-channel (node summary of the maps)', 'raw (from the maps)', 'window', '20 C', '420', '280', 'dDTF-GL+ (4)'),
    ('spec', 'band power', 'log band power and relative band power in 5 bands (1–3, 4–7, 8–13, 14–30, 31–50 Hz)', 'in-channel', 'raw',
     'window', '10 C', '210', '140', 'dDTF-GL+ (4)'),
    ('spect', 'band power per 1 s', 'log band power in the 5 bands of each 1-s segment', 'in-channel', 'raw', '1-s segments', '5 C S', '420',
     '280', 'dDTF-GL+ (4)'),
    ('wav', 'wavelet sub-band energy', 'DWT (db4) down to the band below ~4 Hz; per sub-band: log energy, relative energy, kurtosis', 'in-channel',
     'raw', 'window', '3 C (L + 1)', '378', '210', 'feature search (14)'),
    ('wavt', 'wavelet energy per 1 s', 'log energy of each DWT sub-band in each 1-s part', 'in-channel', 'raw', '1-s segments', 'C (L + 1) S',
     '504', '280', 'feature search (14)'),
    ('wava', 'slow waveform', 'the DWT approximation coefficients themselves: the time-locked waveform below ~4 Hz', 'in-channel', 'raw',
     'window (time course)', 'C T / 2^L', '525', '448', 'feature search (14)'),
    ('ratio', 'band-power ratios', 'log power ratio of every pair of the 5 bands', 'in-channel', 'raw', 'window', '10 C', '210', '140',
     'feature search (14)'),
    ('rtime', 'relative 1-s band power', 'log band power of each 1-s segment minus that of the whole window (change within the window)',
     'in-channel', 'raw', '1-s segments', '5 C S', '420', '280', 'feature search (14)'),
    ('asym', 'left–right asymmetry', 'log band power left minus right for homologous channel pairs (C3 / C4, …), window and each 1-s segment',
     'cross-channel (homologous pairs)', 'raw', 'window + 1-s segments', '5 P (1 + S)', '200', '175', 'feature search (14)'),
    ('stat', 'statistics', 'log variance, skewness, kurtosis, Hjorth mobility and complexity, log line length, zero-crossing rate, log '
     'peak-to-peak', 'in-channel', 'raw', 'window', '8 C', '168', '112', 'feature search (14)'),
    ('statt', 'statistics per 1 s', 'log variance, Hjorth mobility and complexity of each 1-s segment', 'in-channel', 'raw', '1-s segments',
     '3 C S', '252', '168', 'feature search (14)'),
    ('coh', 'coherence', 'magnitude-squared coherence of every channel pair, mean over each band (Welch, 1-s segments)', 'cross-channel '
     '(every pair, undirected)', 'raw', 'window', '5 C (C − 1) / 2', '1,050', '455', 'feature search (14)'),
    ('icoh', 'imaginary coherency', 'magnitude of the imaginary part of coherency of every pair and band: blind to zero-lag volume conduction',
     'cross-channel (every pair, undirected)', 'raw', 'window', '5 C (C − 1) / 2', '1,050', '455', 'feature search (14)'),
    ('ent', 'entropy / fractal / 1/f', 'spectral entropy, 95% spectral edge, spectral centroid, 1/f exponent and offset, permutation entropy '
     '(2 delays), Higuchi, Katz and Petrosian fractal dimension', 'in-channel', 'raw', 'window', '10 C', '210', '–', 'extension'),
    ('wpli', 'weighted phase lag index', 'phase coupling of every channel pair and band, blind to zero-lag volume conduction', 'cross-channel '
     '(every pair, undirected)', 'raw', 'window', '5 C (C − 1) / 2', '1,050', '–', 'extension'),
    ('fbcov', 'band covariances', 'channel covariance of the band-passed window in 9 bands from 1 to 40 Hz; input to ts and csp only',
     'cross-channel (every pair)', 'raw (not used directly)', 'window', '9 C (C + 1) / 2', '2,079', '–', 'extension'),
    ('ts', 'tangent space', 'each band covariance whitened by the training subjects\' log-Euclidean mean and mapped by the matrix logarithm',
     'cross-channel', 'generated (fitted on the training subjects)', 'window', '9 C (C + 1) / 2', '2,079', '–', 'extension'),
    ('csp', 'filter-bank CSP', 'per band, spatial filters from the training subjects\' class covariances; log share of each filter\'s '
     'variance', 'cross-channel (spatial filters)', 'generated (fitted on the training subjects)', 'window', '9 × 6 (2 classes), 9 × 4 K',
     '144', '–', 'extension'),
    ('ctx', 'neighbouring epochs', 'Sleep-EDF-78: the chosen blocks of the ±1 or ±2 neighbouring 30-s epochs inside the 20-epoch sequence the '
     'networks see', 'as the blocks', 'context (raw features of the neighbours)', 'neighbouring epochs', '(2K + 1) × blocks', '–', '–',
     'extension'),
    ('lnt', 'LNT projections', 'Least-squares Normal Transform (the authors\' code): supervised linear projections of the selected features, '
     'added to them', 'as the input', 'generated (fitted on the training subjects)', '–', '≈ F / 8 (2 classes), F / 4', '≈ 290', '≈ 85',
     'every variant'),
    ('lda', 'LDA / SVM decision values', 'linear discriminant, linear SVM, RBF SVM fitted on the selected features; their decision values '
     '(out-of-fold, grouped by subject), one per class (one with 2 classes)', 'as the input', 'generated (fitted on the training subjects)',
     '–', '1 or K each', '4 each', '1 each', 'tuned chains (dDTF-GL+ and later)'),
]
FEATURE_NOTES = ('C channels (BCI-IV-2a 21 for the maps, 22 elsewhere; STEW 14), S 1-s segments in the window (4 on both), L DWT levels '
                 '(5 at 200 Hz, 4 at 128 Hz), P homologous left–right pairs, K classes, F features after selection. Not features: DFT '
                 '(keeps the features with the best training-set class separation, a fraction of them) and AXB (keeps those an XGBoost on '
                 'the training subjects gains from) select; HMM smoothing (Sleep-EDF-78, the extension) post-processes the probabilities.')


def variant_blocks(ds, m):
    """(blocks, generated, chain) of variant m's configuration on ds (subject K-fold, fold 0, seed 0), or None."""
    if m == 'ddtf-gl':
        return ['ddtf'], [], 'dft=0.5;axb=1;proj=lnt;depth=3;trees=500;lr=0.1'
    if m == 'ddtf-gl-plus':
        if ds.startswith('STEW'):          # STEW's K-fold runs are its earlier experiment's 7 folds
            f = os.path.join(_CV_RUNS, '../../../stew-cbramod-pipeline/logs/runs',
                             f'{ {"STEW-rest": "rest-task", "STEW-rating3": "rating3"}[ds]}__fold0__ddtf-gl-plus__s0', 'metrics.json')
            if not os.path.exists(f):
                return None
            mo = re.search(r'feat=([^;]+);(.*)', json.load(open(f)).get('config', ''))
            return (mo.group(1).split('+'), [], mo.group(2)) if mo else None
        f = os.path.join(_CV_RUNS, f'{ds}__kfold__fold000__ddtf-gl-plus__s0', 'log.txt')
        mo = re.search(r'feat=([^;]+);(dft=[^;]+;axb=[^;]+;proj=[^;]+;depth=[^;]+;trees=[^;]+;lr=[^;\s]+)', open(f).read()) if os.path.exists(f) else None
        return (mo.group(1).split('+'), [], mo.group(2)) if mo else None
    f = os.path.join(_FS_LOGS, ds, 'cv', f'{ds}__kfold__fold000__{m}__s0', 'metrics.json')
    if not os.path.exists(f):
        return None
    x = json.load(open(f))
    return x['feat'].split('+'), [g for g in (x.get('gen') or '').split(',') if g], x['chain']


def feature_use():
    """{feature code: {variant: [datasets]}} from the variants' configurations (the extension: every fold's choice)."""
    use = {}

    def add(code, v, ds):
        use.setdefault(code, {}).setdefault(v, [])
        if SHORT[ds] not in use[code][v]:
            use[code][v].append(SHORT[ds])
    for v in ('ddtf-gl', 'ddtf-gl-plus', 'ddtf-gl-shared', 'ddtf-gl-pd', 'ddtf-gl-mi', 'ddtf-gl-pdx'):
        for ds in DATASETS:
            c = variant_blocks(ds, v)
            if not c:
                continue
            blocks, gens, chain = c
            for b in blocks:
                add('graph' if b == 'graph' else b, v, ds)
            proj = dict(kv.split('=') for kv in chain.split(';') if '=' in kv).get('proj', 'lnt').split('+')
            if 'lnt' in proj:
                add('lnt', v, ds)
            if set(proj) & {'lda', 'svml', 'svmr'}:
                add('lda', v, ds)
    f = os.path.join(HERE, 'results', 'pdx_ablation.json')
    if os.path.exists(f):
        for ds, a in json.load(open(f)).items():
            for cand in a.get('chosen', {}).values():
                for part in (cand or '').split('+'):
                    code = {'ctx1': 'ctx', 'ctx2': 'ctx'}.get(part, part)
                    if code in ('ts', 'csp', 'wpli', 'ent', 'ctx'):
                        add(code, 'ddtf-gl-pdx', ds)
                        if code in ('ts', 'csp'):
                            add('fbcov', 'ddtf-gl-pdx', ds)
    return use


def feature_rows():
    use = feature_use()
    rows = []
    for code, name, what, chan, kind, time_, size, bci, stew, pool in FEATURES:
        u = use.get(code, {})
        used = '; '.join(f'{MLABEL[v].replace("dDTF-GL ", "")}: ' + (', '.join(d) if len(d) < 9 else 'all 9')
                         for v, d in u.items()) if u else 'not chosen'
        rows.append((code, name, what, chan, kind, time_, size, bci, stew, pool, used))
    return rows


def na(m, ds):
    """Why model m has no result on dataset ds by design ('' if it should have one)."""
    if m == 'lseqsleepnet' and ds != 'SleepEDF':
        return 'off-label' if ds.startswith('STEW') else 'n.a.'
    if m == 'ddtf-gl-pdx' and ds not in PDX:
        return 'not run'
    return ''


def expected_seeds(ds, proto):
    if proto == 'loso' or ds == 'SleepEDF':
        return {0}
    return set(range(5)) if ds.startswith('STEW') else {0, 1, 2}


def partial(r, ds, proto):
    return not expected_seeds(ds, proto) <= set(r['seeds_complete'])


def head(ds):
    return 'kappa' if ds == 'SleepEDF' else 'accuracy' if ds.startswith('STEW') else 'balanced_acc'


def ranked(ds, proto, res, alone=None):
    """Every model with a result, best first; alone=<dDTF-GL variant>: the other models and that variant only."""
    rows = [r for (d, p, m), r in res.items() if d == ds and p == proto and r.get('pooled') and
            not (m == 'lseqsleepnet' and ds.startswith('STEW')) and (alone is None or m not in DDTF or m == alone)]
    return sorted(rows, key=lambda r: -r['pooled'][head(ds)][0])


def p_value(ds, proto, a, b, per_run):
    h = head(ds)
    if proto == 'loso':
        x, y = a.get('subject_accuracy', {}), b.get('subject_accuracy', {})
        k = sorted(set(x) & set(y))
        u, v = np.array([x[s] for s in k]), np.array([y[s] for s in k])
    else:
        x, y = per_run.get((ds, proto, a['model']), {}), per_run.get((ds, proto, b['model']), {})
        seeds = set(a['seeds_complete']) & set(b['seeds_complete'])
        k = sorted(key for key in set(x) & set(y) if key[0] in seeds)
        u, v = np.array([x[q][h] for q in k]), np.array([y[q][h] for q in k])
    if len(k) < 6:
        return None
    if np.all(u == v):
        return 1.0
    # the method is fixed here, not left to scipy's default, which changed between versions (1.13 runs the exact test on up to 50 pairs
    # even with ties, 1.17 switches to the normal approximation when there are ties or zeros): exact only for up to 50 pairs with no
    # zero and no tied |difference| (the exact null distribution assumes neither), otherwise the normal approximation with tie correction
    d = u - v
    nz = np.abs(d[d != 0])
    exact = len(d) <= 50 and len(nz) == len(d) and len(np.unique(nz)) == len(nz)
    return float(wilcoxon(u, v, method='exact' if exact else 'approx').pvalue)


def fmt_p(p):
    return '–' if p is None else ('p < 0.001' if p < 0.001 else f'p = {p:.3f}')


class Tables:
    def __init__(self, col):
        results = json.load(open(os.path.join(col, 'results.json')))
        runs = json.load(open(os.path.join(col, 'runs.json')))
        # only the models of MODELS: a variant still being run elsewhere (the nested search's runs share the feature search's logs/<t>/cv)
        # joins the tables when it is added to MODELS
        self.res = {(r['dataset'], r['protocol'], r['model']): r for r in results if r['model'] in MODELS}
        self.per_run = {}
        for r in runs:
            if r['model'] not in MODELS:
                continue
            self.per_run.setdefault((r['dataset'], r['protocol'], r['model']), {})[(r['seed'], r['fold'])] = r['metrics']
        self.fixed = json.load(open(os.path.join(HERE, 'fixed_split.json')))
        self.col = col
        self.rank = {}
        for ds in DATASETS:
            for proto in ('kfold', 'loso'):
                rows = ranked(ds, proto, self.res)
                for i, r in enumerate(rows):
                    self.rank[(ds, proto, r['model'])] = (i + 1, len(rows))

    def score(self, ds, proto, m, rank=True, sd=False):
        r = self.res.get((ds, proto, m))
        if not r or not r.get('pooled'):
            if r and r['seeds_incomplete']:
                done = sum(r['seeds_incomplete'].values())
                return f'running ({done}/{r["n_folds"] * max(1, len(r["seeds_incomplete"]))})'
            return '–'
        v = r['pooled'][head(ds)]
        s = f'{v[0]:.4f}'
        if sd and v[1] is not None:
            s += f' ± {v[1]:.4f}'
        if rank and (ds, proto, m) in self.rank:
            s += ' ({} / {})'.format(*self.rank[(ds, proto, m)])
        if partial(r, ds, proto):
            s += ' ᵃ'
        return s

    def fixed_score(self, ds, m):
        v = self.fixed['scores'].get(m, {}).get(ds)
        return '–' if v is None else f'{v:.4f}'

    def overview(self):
        out = ['| Group | Model | ' + ' | '.join(SHORT[d] for d in DATASETS) + ' |', '|---|---|' + '---|' * len(DATASETS)]
        for m in MODELS:
            cells = []
            for ds in DATASETS:
                if na(m, ds):
                    cells.append(na(m, ds))
                    continue
                c = self.score(ds, 'kfold', m)
                c = '…' if c == '–' else c                     # not run yet
                if self.rank.get((ds, 'kfold', m), (0,))[0] == 1:
                    c = f'**{c}**'
                cells.append(c)
            name = f'**{MLABEL[m]}**' if m.startswith('ddtf') else MLABEL[m]
            out.append(f'| {GROUP[m]} | {name} | ' + ' | '.join(cells) + ' |')
        return '\n'.join(out)

    def by_dataset(self):
        out = []
        for ds in DATASETS:
            rows = ranked(ds, 'kfold', self.res)
            if not rows:
                continue
            best = rows[0]
            k = best['n_folds']
            out += [f'**{DLABEL[ds]}** ({head(ds).replace("_", " ")}; K = {k}; fixed split: {self.fixed["splits"][ds]})', '',
                    '| Rank | Model | K-fold: score ± SD over seeds | vs. best | LOSO (rank) | Fixed split, earlier |', '|---|---|---|---|---|---|']
            listed = set()
            for i, r in enumerate(rows):
                m = r['model']
                listed.add(m)
                p = None if r is best else p_value(ds, 'kfold', best, r, self.per_run)
                name = f'**{MLABEL[m]}**' if m.startswith('ddtf') else MLABEL[m]
                out.append(f'| {i + 1} | {name} | {self.score(ds, "kfold", m, rank=False, sd=True)} | {"best" if r is best else fmt_p(p)} | '
                           f'{self.score(ds, "loso", m)} | {self.fixed_score(ds, m)} |')
            for m in MODELS:                     # models still running under K-fold
                if m in listed or na(m, ds):
                    continue
                if (ds, 'kfold', m) in self.res or (ds, 'loso', m) in self.res:
                    out.append(f'| – | {MLABEL[m]} | {self.score(ds, "kfold", m)} | – | {self.score(ds, "loso", m)} | {self.fixed_score(ds, m)} |')
            out.append('')
        return '\n'.join(out).rstrip()

    def ddtf(self):
        out = []
        for pair, names in ((('ddtf-gl', 'ddtf-gl-plus'), ('dDTF-GL', 'dDTF-GL+')),
                            (('ddtf-gl-shared', 'ddtf-gl-pd', 'ddtf-gl-mi'), ('Shared set', 'Per-dataset set', 'Motor-imagery set'))):
            out += ['' if out else None, '| Dataset | Metric | ' + ' | '.join(f'{n}: K-fold | LOSO | fixed split' for n in names) +
                    ' | Best other model, K-fold |', '|---|---|' + '---|---|---|' * len(names) + '---|']
            for ds in DATASETS:
                rows = [r for r in ranked(ds, 'kfold', self.res) if not r['model'].startswith('ddtf')]
                other = f'{MLABEL[rows[0]["model"]]} {rows[0]["pooled"][head(ds)][0]:.4f}' if rows else '–'
                cells = []
                for m in pair:
                    cells += [na(m, ds)] * 3 if na(m, ds) else [self.score(ds, 'kfold', m), self.score(ds, 'loso', m), self.fixed_score(ds, m)]
                out.append(f'| {SHORT[ds]} | {head(ds).replace("_", " ")} | ' + ' | '.join(cells) + f' | {other} |')
        return '\n'.join(x for x in out if x is not None)

    def ranks(self):
        out = ['| Group | Model | ' + ' | '.join(SHORT[d] for d in DATASETS) + ' |', '|---|---|' + '---|' * len(DATASETS)]
        for m in MODELS:
            cells = []
            for ds in DATASETS:
                rk = self.rank.get((ds, 'kfold', m))
                if rk is None:
                    cells.append('n.a.' if na(m, ds) else '…')
                else:
                    cells.append(f'**{rk[0]}** / {rk[1]}' if rk[0] == 1 else f'{rk[0]} / {rk[1]}')
            out.append(f'| {GROUP[m]} | {MLABEL[m]} | ' + ' | '.join(cells) + ' |')
        return '\n'.join(out)

    def ddtf_alone(self):
        """Each dDTF-GL variant ranked alone with the other models (no other dDTF-GL variant in the field): a summary, then each
        variant's full rank grid."""
        def cell(ds, v, m):
            if na(m, ds):
                return na(m, ds)
            rows = ranked(ds, 'kfold', self.res, alone=v)
            r = self.res.get((ds, 'kfold', m))
            if not r or not r.get('pooled'):
                return '…'
            i = rows.index(r)
            return f'**1** / {len(rows)}' if i == 0 else f'{i + 1} / {len(rows)}'
        out = ['| dDTF-GL variant | ' + ' | '.join(SHORT[d] for d in DATASETS) + ' |', '|---|' + '---|' * len(DATASETS)]
        for v in DDTF:
            cells = []
            for ds in DATASETS:
                r = self.res.get((ds, 'kfold', v))
                if na(v, ds) or not r or not r.get('pooled'):
                    cells.append(na(v, ds) or '…')
                    continue
                rows = ranked(ds, 'kfold', self.res, alone=v)
                i = rows.index(r)
                p = None if i == 0 else p_value(ds, 'kfold', rows[0], r, self.per_run)
                c = f'{r["pooled"][head(ds)][0]:.3f} ({i + 1} / {len(rows)}' + ('' if p is None else ', ' + fmt_p(p)) + ')'
                cells.append(f'**{c}**' if i == 0 else c)
            out.append(f'| **{MLABEL[v]}** | ' + ' | '.join(cells) + ' |')
        for v in DDTF:
            out += ['', f'**{MLABEL[v]} with the other models**', '',
                    '| Model | ' + ' | '.join(SHORT[d] for d in DATASETS) + ' |', '|---|' + '---|' * len(DATASETS)]
            for m in [m for m in MODELS if m not in DDTF] + [v]:
                name = f'**{MLABEL[m]}**' if m == v else MLABEL[m]
                out.append(f'| {name} | ' + ' | '.join(cell(ds, v, m) for ds in DATASETS) + ' |')
        return '\n'.join(out)

    def pdx(self):
        """The per-dataset set, extended: against the per-dataset set, the candidates the folds chose, and the ablation."""
        f = os.path.join(self.col, 'pdx_ablation.json')
        abl = json.load(open(f)) if os.path.exists(f) else {}
        out = ['| Dataset | Metric | Per-dataset set | Extended | Change | p | Rank alone: before → after | Chosen in the folds (inner CV) |',
               '|---|---|---|---|---|---|---|---|']
        for ds in PDX:
            a, b = self.res.get((ds, 'kfold', 'ddtf-gl-pd')), self.res.get((ds, 'kfold', 'ddtf-gl-pdx'))
            ch = abl.get(ds, {}).get('chosen', {})
            counts = {}
            for c in ch.values():
                if c:
                    counts[c] = counts.get(c, 0) + 1
            chosen = ', '.join(f'{CAND.get(c, c)} ×{n}' for c, n in sorted(counts.items(), key=lambda kv: -kv[1])) or '…'
            if not (a and a.get('pooled') and b and b.get('pooled')):
                done = len(abl.get(ds, {}).get('finished', []))
                out.append(f'| {SHORT[ds]} | {head(ds).replace("_", " ")} | {self.score(ds, "kfold", "ddtf-gl-pd", rank=False)} | running '
                           f'({done}/{abl.get(ds, {}).get("n_folds", "…")} folds) | | | | {chosen} |')
                continue
            sa, sb = a['pooled'][head(ds)][0], b['pooled'][head(ds)][0]
            p = p_value(ds, 'kfold', a, b, self.per_run)
            ra = ranked(ds, 'kfold', self.res, alone='ddtf-gl-pd')
            rb = ranked(ds, 'kfold', self.res, alone='ddtf-gl-pdx')
            out.append(f'| {SHORT[ds]} | {head(ds).replace("_", " ")} | {sa:.3f} | **{sb:.3f}** | {sb - sa:+.3f} | {fmt_p(p) if p is not None else "–"} | '
                       f'{ra.index(a) + 1} / {len(ra)} → {rb.index(b) + 1} / {len(rb)} | {chosen} |')
        rows = [ds for ds in PDX if ds in abl]
        if rows:
            out += ['', '**Ablation: every candidate on every fold** (each candidate ran on every fold and seed; only the one chosen by inner '
                    'CV in a fold enters the extended variant, so these test scores are not a selection)', '']
            for ds in rows:
                v = abl[ds]
                out += [f'*{SHORT[ds]}* ({head(ds).replace("_", " ")}, K-fold; inner-CV selection by {v["selection_metric"].replace("_", " ")})', '',
                        '| Candidate | K-fold score | Folds that chose it |', '|---|---|---|']
                for c in v['candidates']:
                    r = v['ablation'].get(c, {})
                    sc = f'{r["pooled"][head(ds)]:.3f}' if r.get('pooled') else 'running'
                    n = sum(1 for x in v['chosen'].values() if x == c)
                    out.append(f'| {CAND.get(c, c)} | {sc} | {n} / {v["n_folds"]} |')
                out.append('')
        return '\n'.join(out).rstrip()

    def cheap(self):
        """For each setting: the best dDTF-GL variant and the variant with the fewest FLOPs at the same rank."""
        out = ['| Setting | Best dDTF-GL variant (rank alone) | Score | MFLOPs | Fewest FLOPs at the same rank | Score (p against the best) | MFLOPs '
               '| FLOPs |', '|---|---|---|---|---|---|---|---|']
        for ds in DATASETS:
            bc = cheapest_same_rank(self, ds)
            if bc is None:
                continue
            (rk, n, bv, bs, bf, br), (_, _, cv, cs, cf, cr) = bc
            if cv == bv:
                out.append(f'| {SHORT[ds]} | {MLABEL[bv]} ({rk} / {n}) | {bs:.3f} | {fmt_mflops(bf)} | the same (already the cheapest) | | | |')
                continue
            p = p_value(ds, 'kfold', br, cr, self.per_run)
            out.append(f'| {SHORT[ds]} | {MLABEL[bv]} ({rk} / {n}) | {bs:.3f} | {fmt_mflops(bf)} | {MLABEL[cv]} ({rk} / {n}) | {cs:.3f} '
                       f'({fmt_p(p) if p is not None else "–"}) | {fmt_mflops(cf)} | ÷{bf / cf:,.0f} |')
        return '\n'.join(out)

    def bestsetting(self):
        """Per dataset: the best dDTF-GL setting (rank alone with the other methods, then FLOPs) and every other method."""
        out = []
        for ds in DATASETS:
            bs = best_setting(self, ds)
            if bs is None:
                continue
            line, rows = bs
            out += [f'**{SHORT[ds]}** — {line}', '', '| Rank | Model | Features / input | Settings | Score | MFLOPs |', '|---|---|---|---|---|---|']
            for rk, n, m, feats, sets, sc, f, dd in rows:
                name = f'**{MLABEL[m]}**' if dd else MLABEL[m]
                out.append(f'| {"**" + str(rk) + "**" if dd else rk} / {n} | {name} | {feats} | {sets} | {sc:.3f} | {fmt_mflops(f)} |')
            out.append('')
        return '\n'.join(out).rstrip()

    def xgbtune(self):
        f = os.path.join(self.col, 'xgb_tuning.json')
        if not os.path.exists(f):
            return 'running'
        out = ['| Setting | Base | Metric | Base score | Tuned | Change (p) | Rank alone: before → after | Chosen in the '
               'fold-seed runs | Best candidate with hindsight |', '|---|---|---|---|---|---|---|---|---|']
        for o in json.load(open(f)):
            ch = ', '.join(f'{c} ×{n}' for c, n in sorted(o['chosen'].items(), key=lambda kv: -kv[1]))
            b, v = o['best_candidate']
            out.append(f"| {SHORT[o['dataset']]} | {MLABEL[o['base']]} | {o['metric'].replace('_', ' ')} | {o['base_score']:.3f} | "
                       f"{o['tuned_score']:.3f} | {o['tuned_score'] - o['base_score']:+.3f} ({fmt_p(o['p'])}) | "
                       f"{o['rank_before'][0]} / {o['rank_before'][1]} → {o['rank_after'][0]} / {o['rank_after'][1]} | {ch} | "
                       f"{'the base itself' if b == 'base' else b} {v:.3f} |")
        return '\n'.join(out)

    def improverounds(self):
        f = os.path.join(self.col, 'improve_rounds.json')
        if not os.path.exists(f):
            return 'running'
        R = json.load(open(f))
        out = []
        for ds, rounds in (('SleepEDF', ('2', 'L')), ('BCIC-IV-2a', ('2', '3', '4'))):
            D = R[ds]
            out += [f"**{SHORT[ds]}** ({D['metric'].replace('_', ' ')}; previous best {D['previous']['score']:.3f}, rank alone "
                    f"{D['previous']['rank'][0]} / {D['previous']['rank'][1]})", '',
                    f"| Round | Candidate | Score | Change (p) | Rank alone | vs. {D['networks'][0]['label']} (p) | Train + val (side) | "
                    'Chosen (folds) |', '|---|---|---|---|---|---|---|---|']
            first = D['networks'][0]
            for rnd in rounds:
                R2 = D['rounds'][rnd]
                tv = {c['name']: c['score'] for c in R2['candidates'] if c['trainval']}
                kind = {'2': 'features', '3': 'from the networks', '4': 'time-locked waveform, augmentation', 'L': 'longer second stage'}[rnd]
                for c in [c for c in R2['candidates'] if not c['trainval']]:
                    if rnd in ('3', '4') and c['name'] == 'base':    # the same setting as round 2's first row
                        continue
                    chg = '–' if c['p_base'] is None else f"{c['change']:+.3f} ({fmt_p(c['p_base'])})".replace('-', '−')
                    lab = ('per-dataset set + ±2 epochs (previous best)' if (ds, c['name']) == ('SleepEDF', 'base') else
                           'per-dataset set (previous best)' if c['name'] == 'base' else c['label'])
                    out.append(f"| {kind} | {lab} | {c['score']:.3f} | {chg} | {c['rank'][0]} / {c['rank'][1]} | "
                               f"{fmt_p(c['p_top'][first['model']])} | {tv.get(c['name'], float('nan')):.3f} | "
                               f"{R2['chosen'].get(c['name'], 0)} of {R2['folds']} |")
            out.append('')
        return '\n'.join(out).rstrip()

    def features(self):
        out = ['| Feature (code) | What it is | Channels | Raw / generated | Time scale | Numbers per sample | BCI-IV-2a | STEW | From | '
               'Used by (variant: datasets) |', '|---|---|---|---|---|---|---|---|---|---|']
        for code, name, what, chan, kind, time_, size, bci, stew, pool, used in feature_rows():
            out.append(f'| **{name}** (`{code}`) | {what} | {chan} | {kind} | {time_} | {size} | {bci} | {stew} | {pool} | {used} |')
        return '\n'.join(out + ['', FEATURE_NOTES])

    def ddtf_variants(self):
        out = ['| Variant (as in the tables) | From | Feature blocks | How the blocks are chosen | Chain after the features | Chosen on | Under '
               'subject K-fold |', '|---|---|---|---|---|---|---|']
        for v in VARIANTS:
            out.append(f'| **{MLABEL.get(v["model"], "dDTF-GL+ per dataset, nested")}** | {v["source"]} | {v["blocks"]} | {v["choose"]} | '
                       f'{v["chain"]} | {v["on"]} | {v["kfold"]} |')
        out += [''] + [f'- **{EXPLAIN[k][0]}:** {EXPLAIN[k][1]}' for k in ('blocks', 'nested')]
        return '\n'.join(out)

    def kfold_setting(self):
        out = ['| Dataset | Subjects | K | Fold 0: train / validation / test subjects | Strata | Seeds | Score |', '|---|---|---|---|---|---|---|']
        for ds in DATASETS:
            d = json.load(open(os.path.join(HERE, ('STEW' if ds.startswith('STEW') else ds) + '.json')))
            f = d['kfold'][{'STEW-rest': 'rest-task', 'STEW-rating3': 'rating3'}[ds]] if ds.startswith('STEW') else d['kfold']
            n = len({s for x in f for s in x['test']})
            seeds = '0' if ds == 'SleepEDF' else '0–4' if ds.startswith('STEW') else '0–2'
            strata = {'Mumtaz2016': 'class', 'SleepEDF': 'age'}.get(ds, '–')
            out.append(f'| {SHORT[ds]} | {n} | {len(f)} | {len(f[0]["train"])} / {len(f[0]["val"])} / {len(f[0]["test"])} | {strata} | '
                       f'{seeds} | {dict(balanced_acc="balanced accuracy", kappa="κ").get(head(ds), head(ds))} |')
        out += ['', '- **Folds:** `tools/folds/<dataset>.json`, pinned. Every subject is a test subject in exactly one fold; in each fold 20% of '
                'the non-test subjects (pinned draw) validate and the rest train. STEW\'s folds are its existing 7.',
                '- **Networks:** each dataset\'s shared pipeline unchanged (samples, preprocessing, recipe); the checkpoint is the epoch with '
                'the best validation κ (AUROC on the binary tasks).',
                '- **dDTF-GL variants:** no epochs: each trains on the fold\'s training subjects with its configuration (table above); the '
                'validation subjects are only scored, except for the nested variant, which chooses its configuration by cross-validation '
                'over them and the training subjects.',
                '- **Score:** the test predictions of a seed\'s K folds pooled into one score (every sample predicted once, by a model that '
                'never saw its subject), mean ± SD over seeds; rank among the models with a result; Wilcoxon signed-rank test (two-sided; exact for up to 50 pairs with no ties or zero differences, otherwise the normal approximation with tie correction) over the '
                '(seed, fold) runs both models have (none below 6 pairs).',
                '- **LOSO** (where shown): the same, one subject per test fold, seed 0, tests over subjects.'] + \
              [f'- **{EXPLAIN[k][0]}:** {EXPLAIN[k][1]}' for k in ('windows', 'metric', 'seeds', 'strata')]
        return '\n'.join(out)

    def status(self):
        lines = []
        for proto in ('kfold', 'loso'):
            missing = []
            for ds in DATASETS:
                for m in MODELS:
                    if na(m, ds) in ('n.a.', 'not run') or (m == 'ddtf-gl-pdx' and proto == 'loso'):     # the extension: K-fold only
                        continue
                    if m == 'lseqsleepnet' and ds.startswith('STEW') and proto == 'kfold':
                        continue                  # its STEW K-fold runs are l-seqsleepnet/experiments/stew-offlabel
                    r = self.res.get((ds, proto, m))
                    if not r or not r.get('pooled') or partial(r, ds, proto):
                        missing.append(f'{MLABEL[m]} on {SHORT[ds]}' + (' (seeds 1–2)' if r and r.get('pooled') else ''))
            lines.append(f'- {"K-fold" if proto == "kfold" else "LOSO"}: ' + ('complete' if not missing else 'still running: ' + ', '.join(missing)))
        return '\n'.join(lines)


def main():
    t = Tables(sys.argv[1])
    blocks = {name: getattr(t, name.replace('-', '_'))() for name in ('kfold-setting', 'ddtf-variants', 'overview', 'by-dataset', 'ddtf',
                                                                       'ddtf-alone', 'pdx', 'xgbtune', 'improverounds', 'cheap', 'bestsetting', 'features', 'ranks', 'status')}
    files = sys.argv[sys.argv.index('--write') + 1:] if '--write' in sys.argv else []
    if not files:
        for k, v in blocks.items():
            print(f'<!-- folds:{k} -->\n{v}\n<!-- /folds:{k} -->\n')
    for f in files:
        txt = open(f).read()
        for k, v in blocks.items():
            txt = re.sub(rf'(<!-- folds:{k} -->\n)(?:.*?\n)?(<!-- /folds:{k} -->)', lambda mo: mo.group(1) + v + '\n' + mo.group(2), txt,
                         flags=re.S)
        open(f, 'w').write(txt)
        print('updated', f)


if __name__ == '__main__':
    main()
