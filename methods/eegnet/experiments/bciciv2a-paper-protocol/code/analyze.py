"""Results of the EEGNet paper-protocol runs (run.py) -> results.txt, results.json, summary rows.

The paper reports SMR accuracy only as bar charts (Lawhern et al. 2018, arXiv v4: Fig. 3, within-subject; Fig. 5, cross-subject), with
error bars of 2 standard errors of the mean; the values below were read off the figures (to about ±0.01):
  within-subject: EEGNet-8,2 0.68, EEGNet-4,2 0.63 (FBCSP 0.68, ShallowConvNet 0.70, DeepConvNet 0.51)
  cross-subject:  EEGNet-8,2 0.40, EEGNet-4,2 0.40 (FBCSP 0.33, DeepConvNet and ShallowConvNet 0.40)
Statistics as in the paper: within-subject, the mean over all folds and subjects (here also over seeds) and its standard error over the
9 subject means; cross-subject, "the mean and standard error ... over the 90 folds". Also given: the last epoch (no validation stopping)
and the epoch with the best validation accuracy, from the saved curves.

usage: python analyze.py <runs dir> <out dir>
"""
import glob
import json
import os
import sys

import numpy as np

PAPER = {('within', '8,2'): 0.68, ('within', '4,2'): 0.63, ('within-both', '8,2'): 0.68, ('within-both', '4,2'): 0.63,
         ('cross', '8,2'): 0.40, ('cross', '4,2'): 0.40}


def main():
    runs, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    rows, lines = [], []
    for proto in ('within', 'within-both', 'cross'):
        for v in ('8,2', '4,2'):
            files = sorted(glob.glob(os.path.join(runs, f'{proto}_S*_EEGNet-{v.replace(",", "-")}*.json')))
            files = [f for f in files if os.path.basename(f).split('_S')[0] == proto]
            if not files:
                continue
            per_subject, folds, last, bestacc = {}, [], [], []
            for f in files:
                r = json.load(open(f))
                c = np.load(f[:-5] + '_curves.npz')
                for x in r['results']:
                    key = f"fold{x['fold']}" if proto != 'cross' else f"repeat{x['repeat']}"
                    per_subject.setdefault(r['subject'], []).append(x['test_acc'])
                    folds.append(x['test_acc'])
                    last.append(float(c[f'{key}__test_acc'][-1]))
                    bestacc.append(float(c[f'{key}__test_acc'][int(np.argmax(c[f'{key}__val_acc']))]))
            subj = np.array([np.mean(per_subject[s]) for s in sorted(per_subject)])
            if proto != 'cross':
                mean, se, n = float(np.mean(folds)), float(subj.std(ddof=1) / np.sqrt(len(subj))), len(folds)
            else:
                mean, se, n = float(np.mean(folds)), float(np.std(folds, ddof=1) / np.sqrt(len(folds))), len(folds)
            row = dict(protocol=proto, variant=f'EEGNet-{v}', n_runs=n, subjects=len(subj), accuracy=mean, se=se, paper=PAPER[(proto, v)],
                       per_subject={int(s): float(np.mean(per_subject[s])) for s in sorted(per_subject)},
                       last_epoch=float(np.mean(last)), best_val_acc_epoch=float(np.mean(bestacc)))
            rows.append(row)
            lines.append(f"{proto:11s} EEGNet-{v}: accuracy {mean:.4f} (2 SE {2 * se:.4f}; {n} runs, {len(subj)} subjects) | paper ~{PAPER[(proto, v)]:.2f}"
                         f" | last epoch {row['last_epoch']:.4f} | best-val-acc epoch {row['best_val_acc_epoch']:.4f}")
            lines.append('    per subject: ' + ' '.join(f'S{s} {a:.3f}' for s, a in row['per_subject'].items()))
    json.dump(rows, open(os.path.join(out, 'results.json'), 'w'), indent=1)
    open(os.path.join(out, 'results.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
