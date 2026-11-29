"""STEW's K-fold runs already exist (its 7 pinned folds, seeds 0-4, in each model's STEW experiment): link them under the run names of
collect.py, so STEW's K-fold and LOSO results come out of one collector.  python link_stew_kfold.py <out dir>"""
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
M = os.path.normpath(os.path.join(HERE, '../../methods'))
SOURCES = {   # model -> experiment holding its STEW runs (<task>__fold<k>__<model>__s<seed>)
    'eegnet': 'eegnet/experiments/stew-cbramod-pipeline', 'conformer': 'eeg-conformer/experiments/stew-cbramod-pipeline',
    'bd-atcnet': 'atcnet/experiments/braindecode-stew', 'bd-deepsleepnet': 'deepsleepnet/experiments/braindecode-stew',
    'dgcnn': 'dgcnn/experiments/stew-cbramod-pipeline', 'labram': 'labram/experiments/stew-cbramod-pipeline',
    'cbramod': 'cbramod/experiments/finetune-stew', 'ddtf-gl': 'ddtf-gl/experiments/stew-cbramod-pipeline',
    'ddtf-gl-plus': 'ddtf-gl/experiments/stew-cbramod-pipeline'}
TASK = {'rest-task': 'STEW-rest', 'rating3': 'STEW-rating3'}
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
n = 0
for model, exp in SOURCES.items():
    for d in sorted(glob.glob(os.path.join(M, exp, 'logs/runs', f'*__fold*__{model}__s*'))):
        task, fold, m, seed = os.path.basename(d).split('__')
        if m != model:
            continue
        link = os.path.join(out, f'{TASK[task]}__kfold__fold{int(fold[4:]):03d}__{model}__{seed}')
        if not os.path.islink(link):
            os.symlink(os.path.abspath(d), link)
        n += 1
print(n, 'STEW K-fold runs linked into', out)
