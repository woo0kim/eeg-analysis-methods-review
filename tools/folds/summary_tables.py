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
          'ddtf-gl-shared', 'ddtf-gl-pd']
MLABEL = {'eegnet': 'EEGNet', 'conformer': 'EEG Conformer', 'bd-atcnet': 'ATCNet (bd)', 'bd-deepsleepnet': 'DeepSleepNet (bd)', 'dgcnn': 'DGCNN',
          'labram': 'LaBraM-Base', 'cbramod': 'CBraMod', 'lseqsleepnet': 'L-SeqSleepNet', 'ddtf-gl': 'dDTF-GL', 'ddtf-gl-plus': 'dDTF-GL+',
          'ddtf-gl-shared': 'dDTF-GL, shared set', 'ddtf-gl-pd': 'dDTF-GL, per-dataset set'}
GROUP = {'labram': 'Foundation', 'cbramod': '', 'eegnet': 'Small, raw input', 'conformer': '', 'bd-atcnet': '', 'bd-deepsleepnet': 'Sleep',
         'lseqsleepnet': '', 'dgcnn': 'Spectral input', 'ddtf-gl': '', 'ddtf-gl-plus': 'Tuned here', 'ddtf-gl-shared': '', 'ddtf-gl-pd': ''}
# ddtf-gl-shared / ddtf-gl-pd: the dDTF-GL chain on the feature search's blocks (methods/ddtf-gl/experiments/feature-search, runs in its
# logs/<target>/cv): one set for every dataset, and each dataset's own blocks and chain (none on SEED-V and STEW 3 levels: no search ran).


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


def ranked(ds, proto, res):
    rows = [r for (d, p, m), r in res.items() if d == ds and p == proto and r.get('pooled') and
            not (m == 'lseqsleepnet' and ds.startswith('STEW'))]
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
    return 1.0 if np.all(u == v) else float(wilcoxon(u, v).pvalue)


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
        for pair, names in ((('ddtf-gl', 'ddtf-gl-plus'), ('dDTF-GL', 'dDTF-GL+')), (('ddtf-gl-shared', 'ddtf-gl-pd'), ('Shared set', 'Per-dataset set'))):
            out += ['' if out else None, f'| Dataset | Metric | {names[0]}: K-fold | LOSO | fixed split | {names[1]}: K-fold | LOSO | fixed split | '
                    'Best other model, K-fold |', '|---|---|---|---|---|---|---|---|---|']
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
    blocks = {name: getattr(t, name.replace('-', '_'))() for name in ('overview', 'by-dataset', 'ddtf', 'ranks', 'status')}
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
