"""Copy the LOSO / K-fold runs into the repository: each model's runs go to methods/<method>/experiments/subject-cv/logs/runs/<run>/.

Per run: record.json and test.npz (from collect.py's --out directory: fold, subjects, metrics, the test labels, predictions and binary
scores every pooled number is computed from), and from the raw run directory the small text files: log.txt / stdout.txt without progress
bars, per-step logger lines and library warnings,
metrics.json (per-epoch validation / test scores where the pipeline writes them), fold.json (fold_shim.py), host.txt. No checkpoints, no
per-epoch probabilities (LaBraM's preds.npz stays on the servers; the selected epoch's predictions are in test.npz).

usage: python export_runs.py <collect out dir> <raw runs dir> [<raw runs dir> ...]
"""
import glob
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
M = os.path.normpath(os.path.join(HERE, '../../methods'))
METHOD = {'eegnet': 'eegnet', 'conformer': 'eeg-conformer', 'bd-atcnet': 'atcnet', 'bd-deepsleepnet': 'deepsleepnet', 'dgcnn': 'dgcnn',
          'labram': 'labram', 'cbramod': 'cbramod', 'lseqsleepnet': 'l-seqsleepnet', 'ddtf-gl': 'ddtf-gl', 'ddtf-gl-plus': 'ddtf-gl'}
TQDM = re.compile(r'\d+%\|')
STEP = re.compile(r'^(Epoch: \[\d+\]|Test:|Val:)\s+\[\s*\d+/\s*\d+\]')          # LaBraM's per-step logger lines
WARN = re.compile(r'(site-packages/.*Warning|warnings\.warn|^\s+return func\(|UserWarning|FutureWarning)')


def clean_log(src, dst):
    """The log without progress bars, per-step logger lines and library warnings (sklearn warns on every one-class test subject)."""
    out = []
    for line in open(src, errors='replace').read().replace('\r', '\n').split('\n'):
        if not line.strip() or TQDM.search(line) or STEP.search(line) or WARN.search(line):
            continue
        out.append(line)
    open(dst, 'w').write('\n'.join(out) + '\n')


def main():
    col, raws = sys.argv[1], sys.argv[2:]
    raw = {}
    for r in raws:
        for d in glob.glob(os.path.join(r, '*__*__fold*__*__s*')):
            raw[os.path.basename(d)] = d
    n = 0
    for rec in sorted(glob.glob(os.path.join(col, 'runs', '*', 'record.json'))):
        name = os.path.basename(os.path.dirname(rec))
        model = name.split('__')[3]
        dst = os.path.join(M, METHOD[model], 'experiments', 'subject-cv', 'logs', 'runs', name)
        os.makedirs(dst, exist_ok=True)
        for f in ('record.json', 'test.npz'):
            shutil.copy2(os.path.join(os.path.dirname(rec), f), os.path.join(dst, f))
        src = raw.get(name)
        if src:
            for f in ('metrics.json', 'fold.json', 'host.txt'):
                if os.path.exists(os.path.join(src, f)):
                    shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
            for f in ('log.txt', 'stdout.txt'):
                if os.path.exists(os.path.join(src, f)):
                    clean_log(os.path.join(src, f), os.path.join(dst, f))
        n += 1
    print('exported', n, 'runs')


if __name__ == '__main__':
    main()
