"""The runs of each dDTF-GL experiment, one per line: <run name> <run_gl.py arguments>.   python jobs.py <experiment>

Run names follow the convention of the pipeline each experiment joins, so the runs sit next to the other models' runs.
Seeds 0-4 everywhere (XGBoost's row and column subsampling in AXB and the classifier; DFT and LNT are deterministic).
"""
import os
import sys

SEEDS = range(5)
EXPERIMENTS = {}


def exp(name):
    def wrap(fn):
        EXPERIMENTS[name] = fn
        return fn
    return wrap


@exp('stew-cbramod-pipeline')
def stew():
    for variant in ('ddtf-gl', 'ddtf-gl-noaxb', 'dwt-gl', 'dwt-gl-axb', 'ddtf-gl-v0', 'ddtf-gl-noaxb-v0'):
        for task in ('rest-task', 'rating3'):
            for s in SEEDS:
                for k in range(7):
                    yield f'{task}__fold{k}__{variant}__s{s}', f'--dataset STEW --protocol cbramod --task {task} --fold {k} --seed {s} --variant {variant}'


@exp('stew-paper-protocol')
def stew6():
    for variant in ('safari-gl', 'ddtf-gl', 'ddtf-gl-v0', 'safari-gl-gpu'):   # Safari et al.'s maps; ours (calibrated, first); GPU
        for protocol in ('si', 'sd', 'sd-blocked'):
            for s in SEEDS:
                for k in range(7):
                    yield f'{protocol}__fold{k}__{variant}__s{s}', f'--dataset STEW-6s --protocol {protocol} --fold {k} --seed {s} --variant {variant}'
    # controls on the bundle's own 4-s windows and folds (training on six folds): raw (as the bundle) or high-passed at 0.3 Hz (shared windows)
    for ds, tag, variants in (('STEW-raw', 'si4raw', ('dwt-gl', 'dc-gl', 'ddtf-gl', 'ddtf-gl-v0')), ('STEW', 'si4hp', ('dwt-gl', 'dc-gl', 'ddtf-gl', 'ddtf-gl-v0'))):
        for v in variants:
            for s in SEEDS:
                for k in range(7):
                    yield f'{tag}__fold{k}__{v}__s{s}', f'--dataset {ds} --protocol si --fold {k} --seed {s} --variant {v}'


@exp('cbramod-splits')
def splits():
    for v in ('ddtf-gl', 'ddtf-gl-v0'):
        for ds in ('MentalArithmetic', 'Mumtaz2016', 'BCIC-IV-2a', 'PhysioNet-MI'):
            for s in SEEDS:
                yield f'{ds}__{v}__s{s}', f'--dataset {ds} --protocol cbramod-split --seed {s} --variant {v}'


@exp('sleepedf-cbramod-pipeline')
def sleep():
    for v in ('ddtf-gl', 'ddtf-gl-v0'):
        for s in SEEDS:
            yield f'SleepEDF__{v}__s{s}', f'--dataset SleepEDF --protocol split --seed {s} --variant {v}'


@exp('seed-cbramod-pipeline')
def seed():
    for ds in ('SEED', 'SEED-V'):
        for split in ('trial555', 'subject'):
            for s in SEEDS:
                yield f'{ds}__{split}__ddtf-gl__s{s}', f'--dataset {ds} --protocol {split} --seed {s} --variant ddtf-gl'
    # the first map settings (ablation): the runs made before the switch to the calibrated maps, not completed afterwards
    for ds, split, seeds in (('SEED', 'trial555', range(5)), ('SEED', 'subject', range(4)), ('SEED-V', 'subject', range(5))):
        for s in seeds:
            yield f'{ds}__{split}__ddtf-gl-v0__s{s}', f'--dataset {ds} --protocol {split} --seed {s} --variant ddtf-gl-v0'


# dDTF-GL+ configuration of each target (feature-tuning/results/results.json), chosen on the fixed splits' validation subjects
PLUS = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../experiments/feature-tuning/results/results.json'))
PINNED_DS = {'BCIC-IV-2a': 'BCIC-IV-2a', 'PhysioNet-MI': 'PhysioNet-MI', 'Mumtaz2016': 'Mumtaz2016', 'MentalArithmetic': 'MentalArithmetic',
             'SleepEDF': 'SleepEDF', 'SEED': 'SEED', 'SEED-V': 'SEED-V', 'STEW-rest': 'STEW', 'STEW-rating3': 'STEW'}


@exp('subject-cv')
def subject_cv():
    """LOSO and subject K-fold (tools/folds): dDTF-GL (the paper's chain) and dDTF-GL+ (its tuned configuration). LOSO: seed 0;
    K-fold: seeds 0-2 (Sleep-EDF: seed 0). STEW's K-fold is its existing 7 folds, already run (stew-cbramod-pipeline): LOSO only."""
    import json
    sel = {r['target']: r['selected'] for r in json.load(open(PLUS))}
    folds_dir = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../tools/folds'))
    for target, ds in PINNED_DS.items():
        pins = json.load(open(os.path.join(folds_dir, f'{ds}.json')))
        task = {'STEW-rest': 'rest-task', 'STEW-rating3': 'rating3'}.get(target)
        for proto in ('loso', 'kfold'):
            if ds == 'STEW' and proto == 'kfold':
                continue
            n = len(pins[proto][task] if task else pins[proto])
            seeds = [0] if proto == 'loso' or ds == 'SleepEDF' else [0, 1, 2]
            extra = f' --task {task}' if task else ''
            for s in seeds:
                for k in range(n):
                    base = f'--dataset {ds} --protocol {proto} --fold {k} --seed {s}{extra}'
                    yield f'{target}__{proto}__fold{k:03d}__ddtf-gl__s{s}', base + ' --variant ddtf-gl'
                    yield f'{target}__{proto}__fold{k:03d}__ddtf-gl-plus__s{s}', base + f' --cfg {sel[target]}'


if __name__ == '__main__':
    for name, args in EXPERIMENTS[sys.argv[1]]():
        print(name, args)
