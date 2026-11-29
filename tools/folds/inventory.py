"""Subjects of every dataset as the shared pipelines hold them -> tools/folds/inventory.json (committed; make_folds.py reads it).

Per dataset: each subject's sample count and class counts, and the fixed split it belonged to (CBraMod's splits, the Sleep-EDF-78
62 / 8 / 8 split, the SEED / SEED-V subject split). Sleep-EDF adds each subject's age (sc_subjects.json); STEW lists the subjects and
which of them have ratings (rating3 task).

Run where the data are (needs lmdb, numpy):  python tools/folds/inventory.py
Paths: EEG_DATA_ROOT (default ~/data), STEW_WORK (finetune-stew's windows.npz, default ~/repro-seed/stew).
"""
import collections
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from subjects import subject_of  # noqa: E402

D = os.path.expanduser(os.environ.get('EEG_DATA_ROOT', '~/data'))
STEW_WORK = os.path.expanduser(os.environ.get('STEW_WORK', '~/repro-seed/stew'))
REPO = os.path.normpath(os.path.join(HERE, '../..'))
LMDB = {'BCIC-IV-2a': 'bciciv2a/processed_inde_avg_filter', 'PhysioNet-MI': 'physio/processed_average',
        'Mumtaz2016': 'mumtaz/processed_lmdb_75hz', 'MentalArithmetic': 'mental_arithmetic/processed',
        'SEED': 'SEED/processed_subject', 'SEED-V': 'SEED-V/processed_subject'}


def lmdb_inventory(name):
    import lmdb
    env = lmdb.open(os.path.join(D, LMDB[name]), readonly=True, lock=False)
    n, cls, part = collections.Counter(), collections.defaultdict(collections.Counter), {}
    with env.begin() as txn:
        keys = pickle.loads(txn.get(b'__keys__'))
        for p in ('train', 'val', 'test'):
            for k in keys[p]:
                s = subject_of(name, k)
                assert part.setdefault(s, p) == p, (name, s, 'in two parts')
                n[s] += 1
                cls[s][int(pickle.loads(txn.get(k.encode()))['label'])] += 1
    env.close()
    subs = sorted(n, key=lambda s: (len(s), s))
    return {'subjects': subs, 'n_samples': {s: n[s] for s in subs}, 'classes': {s: dict(sorted(cls[s].items())) for s in subs},
            'fixed_split': {s: part[s] for s in subs}}


def main():
    out = {}
    for name in LMDB:
        out[name] = lmdb_inventory(name)
        print(name, len(out[name]['subjects']), 'subjects', sum(out[name]['n_samples'].values()), 'samples')
    sl = os.path.join(D, 'sleep_edfx/processed_seq20')
    stats = json.load(open(os.path.join(sl, 'stats.json')))
    split = json.load(open(os.path.join(sl, 'split.json')))
    ages = json.load(open(os.path.join(REPO, 'methods/cbramod/experiments/finetune-sleepedf/results/sc_subjects.json')))
    n, cls = collections.Counter(), collections.defaultdict(collections.Counter)
    for rec, v in stats['nights'].items():
        n[v['subject']] += v['n_seq']
        for c, k in v['class_counts'].items():
            cls[v['subject']][int(c)] += k
    subs = sorted(n)
    part = {s: p for p in ('train', 'val', 'test') for s in split[p]}
    out['SleepEDF'] = {'subjects': subs, 'n_samples': {str(s): n[s] for s in subs}, 'unit': '20-epoch sequences',
                       'classes': {str(s): dict(sorted(cls[s].items())) for s in subs}, 'fixed_split': {str(s): part[s] for s in subs},
                       'age': {str(s): ages[str(s)]['age'] for s in subs}}
    print('SleepEDF', len(subs), 'subjects')
    z = np.load(os.path.join(STEW_WORK, 'windows.npz'))
    subj, rating = z['subject'], z['rating']
    out['STEW'] = {'subjects': sorted(set(subj.tolist())), 'rated': sorted(set(subj[rating > 0].tolist())),
                   'n_samples': {str(s): int((subj == s).sum()) for s in sorted(set(subj.tolist()))}}
    print('STEW', len(out['STEW']['subjects']), 'subjects,', len(out['STEW']['rated']), 'rated')
    json.dump(out, open(os.path.join(HERE, 'inventory.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
