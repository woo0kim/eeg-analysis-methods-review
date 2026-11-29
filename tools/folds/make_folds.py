"""Pinned subject folds for leave-one-subject-out (LOSO) and subject K-fold cross-validation -> tools/folds/<dataset>.json.

Every pipeline in this repository reads these files (tools/folds/README.md), so every model is trained, selected and tested on the same
subjects. The files are committed; this script documents how they were drawn and re-creates them (`--check` compares).

Rules, the same for every dataset:
  LOSO     test = one subject; validation = round(20% of the other subjects) drawn at random (at least 1); training = the rest.
  K-fold   subjects dealt into K folds of near-equal size; test = fold k; validation = round(20% of the non-test subjects) drawn at
           random from them; training = the rest. K = 5, except BCI-IV-2a (9 subjects: K = 3), Sleep-EDF-78 (K = 10, the usual
           choice for this dataset in sleep staging) and STEW (its existing 7 folds, cbramod/finetune-stew/results/folds.json, are kept:
           validation = the next fold).
  Strata   Mumtaz2016 (one class per subject, MDD or healthy): folds and validation draws are stratified by class. Sleep-EDF-78: folds
           are age-stratified (subjects sorted by age and dealt in blocks of K), as the original 62 / 8 / 8 split was. Elsewhere plain
           random draws.
  RNG      numpy.random.default_rng(SeedSequence([20261124, dataset index, protocol, fold])): one stream per draw, so a fold does not
           depend on the others.
STEW has two subject sets: rest-task (48 subjects) and rating3 (the 45 with ratings); LOSO is drawn for each.

usage: python tools/folds/make_folds.py [--check]      (reads tools/folds/inventory.json, written by inventory.py)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = 20261124
DATASETS = ['BCIC-IV-2a', 'PhysioNet-MI', 'Mumtaz2016', 'MentalArithmetic', 'SleepEDF', 'SEED', 'SEED-V', 'STEW']
K = {'BCIC-IV-2a': 3, 'PhysioNet-MI': 5, 'Mumtaz2016': 5, 'MentalArithmetic': 5, 'SleepEDF': 10, 'SEED': 5, 'SEED-V': 5}
VAL_FRACTION = 0.2


def rng(ds, protocol, fold):
    return np.random.default_rng(np.random.SeedSequence([BASE, DATASETS.index(ds), protocol, fold]))


def n_val(n_rest):
    return max(1, int(np.floor(VAL_FRACTION * n_rest + 0.5)))


def draw_val(r, rest, strata):
    """round(20%) of `rest`, stratified by `strata` (subject -> stratum) if given."""
    rest = list(rest)
    pick = lambda grp: [grp[j] for j in r.choice(len(grp), n_val(len(grp)), replace=False)]
    if strata is None:
        return sorted_like(pick(rest), rest)
    out = []
    for c in sorted({strata[s] for s in rest}):
        out += pick([s for s in rest if strata[s] == c])
    return sorted_like(out, rest)


def sorted_like(sub, ref):
    pos = {s: i for i, s in enumerate(ref)}
    return sorted(sub, key=pos.__getitem__)


def fold_entry(subjects, test, val):
    t, v = set(test), set(val)
    assert not t & v
    return {'test': sorted_like(list(test), subjects), 'val': sorted_like(list(val), subjects),
            'train': [s for s in subjects if s not in t and s not in v]}


def loso(ds, subjects, strata=None, tag=0):
    out = []
    for i, s in enumerate(subjects):
        rest = [x for x in subjects if x != s]
        out.append(fold_entry(subjects, [s], draw_val(rng(ds, 10 + tag, i), rest, strata)))
    return out


def kfold(ds, subjects, k, strata=None, age=None):
    r = rng(ds, 1, 0)
    if age is not None:                                   # age-stratified: blocks of k by age, a random fold order within each block
        order = sorted(subjects, key=lambda s: (age[s], subjects.index(s)))
        assign = {}
        for b in range(0, len(order), k):
            block = order[b:b + k]
            for s, f in zip(block, r.permutation(k)[:len(block)]):
                assign[s] = int(f)
        folds = [[s for s in subjects if assign[s] == f] for f in range(k)]
    elif strata is not None:                              # class-stratified: shuffle within class, deal round-robin
        seq = []
        for c in sorted(set(strata.values())):
            grp = [s for s in subjects if strata[s] == c]
            seq += [grp[j] for j in r.permutation(len(grp))]
        folds = [sorted_like(seq[f::k], subjects) for f in range(k)]
    else:
        perm = [subjects[j] for j in r.permutation(len(subjects))]
        folds = [sorted_like(perm[f::k], subjects) for f in range(k)]
    out = []
    for f in range(k):
        rest = [s for s in subjects if s not in set(folds[f])]
        out.append(fold_entry(subjects, folds[f], draw_val(rng(ds, 2, f), rest, strata)))
    return out


def build(inv):
    res = {}
    for ds in DATASETS:
        d = inv[ds]
        if ds == 'STEW':
            stew_k = json.load(open(os.path.join(HERE, '../../methods/cbramod/experiments/finetune-stew/results/folds.json')))
            subs = {'rest-task': d['subjects'], 'rating3': d['rated']}
            kf = {}
            for t in subs:
                ts = stew_k[t]['test_subjects']
                assert sorted(s for f in ts for s in f) == subs[t], t
                kf[t] = [fold_entry(subs[t], ts[f], ts[(f + 1) % 7]) for f in range(7)]
            res[ds] = {'dataset': ds, 'subjects': subs, 'k': 7,
                       'loso': {'rest-task': loso(ds, subs['rest-task'], tag=0), 'rating3': loso(ds, subs['rating3'], tag=1)},
                       'kfold': {'note': 'the existing 7 folds of methods/cbramod/experiments/finetune-stew/results/folds.json: '
                                         'test = fold k, validation = fold k + 1 (mod 7), training = the other five', **kf}}
            continue
        subjects = d['subjects']
        strata = {s: max(d['classes'][str(s)], key=d['classes'][str(s)].get) for s in subjects} if ds == 'Mumtaz2016' else None
        age = {s: d['age'][str(s)] for s in subjects} if ds == 'SleepEDF' else None
        res[ds] = {'dataset': ds, 'subjects': subjects, 'k': K[ds], 'loso': loso(ds, subjects, strata), 'kfold': kfold(ds, subjects, K[ds], strata, age)}
    for ds, r in res.items():                             # every subject tested exactly once per protocol; parts disjoint
        for proto in ('loso', 'kfold'):
            groups = r[proto] if ds != 'STEW' else {t: r[proto][t] for t in ('rest-task', 'rating3')}
            for subs, folds in ([(r['subjects'], groups)] if ds != 'STEW' else [(r['subjects'][t], groups[t]) for t in groups]):
                tested = [s for f in folds for s in f['test']]
                assert sorted(map(str, tested)) == sorted(map(str, subs)), (ds, proto)
                for f in folds:
                    assert sorted(map(str, f['test'] + f['val'] + f['train'])) == sorted(map(str, subs)), (ds, proto)
    return res


def main():
    inv = json.load(open(os.path.join(HERE, 'inventory.json')))
    res = build(inv)
    for ds, r in res.items():
        path = os.path.join(HERE, f'{ds}.json')
        txt = json.dumps(r, indent=1)
        if '--check' in sys.argv:
            same = os.path.exists(path) and open(path).read() == txt
            print(f'{ds}: {"identical" if same else "DIFFERENT"}')
        else:
            open(path, 'w').write(txt)
            subs = r['subjects'] if ds != 'STEW' else r['subjects']['rest-task']
            f0 = r['loso'][0] if ds != 'STEW' else r['loso']['rest-task'][0]
            k0 = r['kfold'][0] if ds != 'STEW' else r['kfold']['rest-task'][0]
            print(f'{ds}: {len(subs)} subjects; LOSO train / val / test {len(f0["train"])} / {len(f0["val"])} / 1; '
                  f'K = {r["k"]}, fold 0 {len(k0["train"])} / {len(k0["val"])} / {len(k0["test"])}')


if __name__ == '__main__':
    main()
