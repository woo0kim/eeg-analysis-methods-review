"""The new dDTF-GL settings under subject K-fold, the repository's protocol since 2026-11-29 (tools/folds; methods/*/experiments/subject-cv):

  ddtf-gl-shared   the shared set (results/finals.json: univ_greedy3), one configuration for every dataset
  ddtf-gl-pd       each dataset's per-dataset blocks with the tuned chain (results/finals.json: pd_full_<target>)

Both configurations were chosen on the fixed splits' validation subjects (reused here, as dDTF-GL+ is in the subject-cv experiment; some
of those subjects are test subjects in these folds, a mild advantage). Folds and seeds as every other model: the pinned K-fold folds of
tools/folds/<dataset>.json, seeds 0-2 (Sleep-EDF-78: seed 0); every run trains on all training windows. STEW's K-fold is its existing
7 folds, so its runs are the final runs of the fixed-split search (seeds 0-4), copied under the K-fold names.

  python fs_cv.py [--targets T1,T2] [--workers 4] [--threads 3]      (FS_MEM_MARGIN_GB as fs_perds.py)

Run directories: $FS_RUNS/<target>/cv/<target>__kfold__fold<NNN>__<model>__s<seed>/ (metrics.json, test_preds.npz, log.txt), the names
and files tools/folds/collect.py reads for dDTF-GL runs.
"""
import argparse
import json
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor

from fs_common import BASE, RUNS, TARGETS, load, run, run_dir

FOLDS = os.path.normpath(os.path.join(BASE, '../../../tools/folds'))
MODELS = {'ddtf-gl-shared': lambda t, fin: fin['univ_greedy3'], 'ddtf-gl-pd': lambda t, fin: fin[f'pd_full_{t}']}


def cv_dir(target, model, fold, seed, proto='kfold'):
    return os.path.join(RUNS, target, 'cv', f'{target}__{proto}__fold{fold:03d}__{model}__s{seed}')


def jobs(target, fin):
    ds = TARGETS[target]['dataset']
    n = len(json.load(open(os.path.join(FOLDS, f'{ds}.json')))['kfold'])
    seeds = [0] if ds == 'SleepEDF' else [0, 1, 2]
    for model, cfg in MODELS.items():
        c = cfg(target, fin)
        for s in seeds:
            for k in range(n):
                yield (target, c['feat'], c['chain'], c['norm'], k, s, model)


def stew(fin):
    """STEW rest vs. task: the fixed-split final runs are its K-fold runs (folds 0-6, seeds 0-4); copied under the K-fold names."""
    for model, cfg in MODELS.items():
        c = cfg('STEW-rest', fin)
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
    ap.add_argument('--targets', default='')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--threads', type=int, default=3)
    a = ap.parse_args()
    fin = load('finals.json')
    targets = a.targets.split(',') if a.targets else list(TARGETS)
    if 'STEW-rest' in targets:
        stew(fin)
        targets.remove('STEW-rest')
    heavy = ['SleepEDF', 'SEED', 'PhysioNet-MI']
    todo = sorted((j for t in targets for j in jobs(t, fin)), key=lambda j: heavy.index(j[0]) if j[0] in heavy else 9)
    todo = [j for j in todo if not os.path.exists(os.path.join(cv_dir(j[0], j[6], j[4], j[5]), 'metrics.json'))]
    print(f'{len(todo)} K-fold runs to do', flush=True)
    lock = threading.Lock()
    done = [0]

    def one(j):
        target, feat, chain, norm, k, s, model = j
        run(target, feat, chain, norm, k, s, a.threads, final=True, protocol='kfold', out=cv_dir(target, model, k, s))
        with lock:
            done[0] += 1
            print(f'{done[0]}/{len(todo)} {target} {model} fold {k} seed {s}', flush=True)

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(one, todo))
    print('all K-fold runs done', flush=True)


if __name__ == '__main__':
    main()
