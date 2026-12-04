"""The new dDTF-GL settings under subject K-fold, the repository's protocol since 2026-11-29 (tools/folds; methods/*/experiments/subject-cv):

  ddtf-gl-shared   the shared set (results/finals.json: univ_greedy3), one configuration for every dataset
  ddtf-gl-pd       each dataset's per-dataset blocks with the tuned chain (results/finals.json: pd_full_<target>)
  ddtf-gl-mi       the motor imagery set (results/finals.json: mi_greedy, wava+rtime+asym, the fixed chain) on every dataset (added
                   2026-12-03; its fixed-split final runs, mi_greedy / mi_greedy_rest, are the same configuration on all seven targets)

Both configurations were chosen on the fixed splits' validation subjects (reused here, as dDTF-GL+ is in the subject-cv experiment; some
of those subjects are test subjects in these folds, a mild advantage). Folds and seeds as every other model: the pinned K-fold folds of
tools/folds/<dataset>.json, seeds 0-2 (Sleep-EDF-78: seed 0); every run trains on all training windows. STEW's K-fold is its existing
7 folds, so its runs are the final runs of the fixed-split search (seeds 0-4), copied under the K-fold names.

  python fs_cv.py [--protocol kfold|loso] [--targets T1,T2] [--workers 4] [--threads 3]      (FS_MEM_MARGIN_GB as fs_perds.py)

--targets SEED-V,STEW-rating3 (fs_common.EXTRA, added 2026-12-03): the shared set only (no per-dataset search ran there); SEED-V
needs its new feature blocks first (fs_features.py SEED-V --kinds wav,wava,asym,statt). STEW 3-level's K-fold runs on its pinned
7 folds (protocols.pinned: the existing folds) with seeds 0-4, as every other model's STEW runs.

--protocol loso (added 2026-12-03): the pinned leave-one-subject-out folds of tools/folds, seed 0 as every other model; STEW rest vs.
task runs its 48 LOSO folds (only its K-fold runs are copies of the fixed-split final runs).

Run directories: $FS_RUNS/<target>/cv/<target>__<kfold|loso>__fold<NNN>__<model>__s<seed>/ (metrics.json, test_preds.npz, log.txt),
the names and files tools/folds/collect.py reads for dDTF-GL runs.
"""
import argparse
import json
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor

from fs_common import ALL_TARGETS, BASE, RUNS, TARGETS, load, run, run_dir

FOLDS = os.path.normpath(os.path.join(BASE, '../../../tools/folds'))
MODELS = {'ddtf-gl-shared': lambda t, fin: fin['univ_greedy3'], 'ddtf-gl-pd': lambda t, fin: fin[f'pd_full_{t}'],
          'ddtf-gl-mi': lambda t, fin: fin['mi_greedy']}
DEFAULT_MODELS = ('ddtf-gl-shared', 'ddtf-gl-pd')


def cv_dir(target, model, fold, seed, proto='kfold'):
    return os.path.join(RUNS, target, 'cv', f'{target}__{proto}__fold{fold:03d}__{model}__s{seed}')


def jobs(target, fin, proto='kfold', models=DEFAULT_MODELS):
    ds = ALL_TARGETS[target]['dataset']
    folds = json.load(open(os.path.join(FOLDS, f'{ds}.json')))[proto]
    n = len(folds[ALL_TARGETS[target]['task']] if isinstance(folds, dict) else folds)        # STEW: folds per task
    # seeds as every other model: LOSO 0; K-fold 0-2, Sleep-EDF-78 0, STEW 0-4 (its K-fold folds are its existing 7)
    seeds = [0] if ds == 'SleepEDF' or proto == 'loso' else list(range(5)) if ds == 'STEW' else [0, 1, 2]
    for model in models:
        if model == 'ddtf-gl-pd' and f'pd_full_{target}' not in fin:      # no per-dataset search on SEED-V and STEW 3-level
            continue
        c = MODELS[model](target, fin)
        for s in seeds:
            for k in range(n):
                yield (target, c['feat'], c['chain'], c['norm'], k, s, model)


def stew(fin, models=DEFAULT_MODELS):
    """STEW rest vs. task: the fixed-split final runs are its K-fold runs (folds 0-6, seeds 0-4); copied under the K-fold names."""
    for model in models:
        c = MODELS[model]('STEW-rest', fin)
        for s in range(5):
            for k in range(7):
                src = run_dir('STEW-rest', c['feat'], c['chain'], c['norm'], k, s, final=True)
                dst = cv_dir('STEW-rest', model, k, s)
                os.makedirs(dst, exist_ok=True)
                for f in ('metrics.json', 'test_preds.npz', 'log.txt'):
                    shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
                open(os.path.join(dst, 'source.txt'), 'w').write(os.path.relpath(src, os.path.join(RUNS, 'STEW-rest')) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--protocol', default='kfold', choices=['kfold', 'loso'])
    ap.add_argument('--targets', default='')
    ap.add_argument('--models', default=','.join(DEFAULT_MODELS), help='comma-separated, from ' + ', '.join(MODELS))
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--threads', type=int, default=3)
    a = ap.parse_args()
    p = a.protocol
    models = [m for m in a.models.split(',') if m]
    fin = load('finals.json')
    targets = a.targets.split(',') if a.targets else list(TARGETS)
    if 'STEW-rest' in targets and p == 'kfold':
        stew(fin, models)
        targets.remove('STEW-rest')
    heavy = ['SleepEDF', 'SEED', 'PhysioNet-MI']
    todo = sorted((j for t in targets for j in jobs(t, fin, p, models)), key=lambda j: heavy.index(j[0]) if j[0] in heavy else 9)
    todo = [j for j in todo if not os.path.exists(os.path.join(cv_dir(j[0], j[6], j[4], j[5], p), 'metrics.json'))]
    print(f'{len(todo)} {p} runs to do', flush=True)
    lock = threading.Lock()
    done = [0]

    def one(j):
        target, feat, chain, norm, k, s, model = j
        run(target, feat, chain, norm, k, s, a.threads, final=True, protocol=p, out=cv_dir(target, model, k, s, p))
        with lock:
            done[0] += 1
            print(f'{done[0]}/{len(todo)} {target} {model} fold {k} seed {s}', flush=True)

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(one, todo))
    print(f'all {p} runs done', flush=True)


if __name__ == '__main__':
    main()
