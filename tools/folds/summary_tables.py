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
          'ddtf-gl-shared', 'ddtf-gl-pd', 'ddtf-gl-mi']
MLABEL = {'eegnet': 'EEGNet', 'conformer': 'EEG Conformer', 'bd-atcnet': 'ATCNet (bd)', 'bd-deepsleepnet': 'DeepSleepNet (bd)', 'dgcnn': 'DGCNN',
          'labram': 'LaBraM-Base', 'cbramod': 'CBraMod', 'lseqsleepnet': 'L-SeqSleepNet', 'ddtf-gl': 'dDTF-GL', 'ddtf-gl-plus': 'dDTF-GL+',
          'ddtf-gl-shared': 'dDTF-GL shared set', 'ddtf-gl-pd': 'dDTF-GL per-dataset set', 'ddtf-gl-mi': 'dDTF-GL motor-imagery set',
          'ddtf-gl-nested': 'dDTF-GL+ per dataset, nested'}
GROUP = {'labram': 'Foundation', 'cbramod': '', 'eegnet': 'Small, raw input', 'conformer': '', 'bd-atcnet': '', 'bd-deepsleepnet': 'Sleep',
         'lseqsleepnet': '', 'dgcnn': 'Spectral input', 'ddtf-gl': '', 'ddtf-gl-plus': 'Tuned here', 'ddtf-gl-shared': '', 'ddtf-gl-pd': '',
         'ddtf-gl-mi': ''}
DDTF = ('ddtf-gl', 'ddtf-gl-plus', 'ddtf-gl-shared', 'ddtf-gl-pd', 'ddtf-gl-mi')
# ddtf-gl-shared / ddtf-gl-pd: the dDTF-GL chain on the feature search's blocks (methods/ddtf-gl/experiments/feature-search, runs in its
# logs/<target>/cv): one set for every dataset, and each dataset's own blocks and chain (none on SEED-V and STEW 3 levels: no search ran);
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
         kfold='the fixed-split choice, run unchanged in every fold; SEED-V and STEW 3-level: search running'),
    dict(model='ddtf-gl-mi', source='feature-search (2026-11-29)', blocks='wava + rtime + asym',
         choose='greedy forward selection on the two motor-imagery datasets\' validation scores', chain=CHAIN_FIXED,
         on='the fixed splits\' validation subjects of BCI-IV-2a and PhysioNet-MI', kfold='the same configuration on every dataset and fold'),
    dict(model='ddtf-gl-nested', source='feature-search, nested (2026-12-04)', blocks='from the same 14',
         choose='per dataset and per K-fold fold: the per-dataset set\'s greedy search and chain stages, scored by 3-fold cross-validation '
                'over the fold\'s own training and validation subjects', chain=CHAIN_TUNED + ', inside each fold',
         on='only the fold\'s non-test subjects', kfold='a configuration of its own in every fold; no test subject is used to choose'),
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


def na(m, ds):
    """Why model m has no result on dataset ds by design ('' if it should have one)."""
    if m == 'lseqsleepnet' and ds != 'SleepEDF':
        return 'off-label' if ds.startswith('STEW') else 'n.a.'
    if m == 'ddtf-gl-pd' and ds in ('SEED-V', 'STEW-rating3'):
        return 'n.a.'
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
        self.res = {(r['dataset'], r['protocol'], r['model']): r for r in results}
        self.per_run = {}
        for r in runs:
            self.per_run.setdefault((r['dataset'], r['protocol'], r['model']), {})[(r['seed'], r['fold'])] = r['metrics']
        self.fixed = json.load(open(os.path.join(HERE, 'fixed_split.json')))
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
              [f'- **{EXPLAIN[k][0]}:** {EXPLAIN[k][1]}' for k in ('metric', 'seeds', 'strata')]
        return '\n'.join(out)

    def status(self):
        lines = []
        for proto in ('kfold', 'loso'):
            missing = []
            for ds in DATASETS:
                for m in MODELS:
                    if na(m, ds) == 'n.a.':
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
                                                                       'ddtf-alone', 'ranks', 'status')}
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
