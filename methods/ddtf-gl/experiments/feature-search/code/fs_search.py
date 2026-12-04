"""The feature search for dDTF-GL / dDTF-GL+, on validation data only.

  python fs_search.py screen  [--targets ...] [--kinds ...]          every single block on every target, fixed chain CHAIN0
  python fs_search.py greedy  --objective mi|all [--pool k1,k2,...]  forward selection of blocks (one representation for the targets)
  python fs_search.py chain   --feat A+B [--objective mi|all]          chain variants (counts, projections, classifier) for one representation
  python fs_search.py final   --label L --feat A+B [--chain C] [--norm none|subject] [--targets ...]   seeds 0-4, test scores

Objectives (validation only):
  mi   mean kappa over BCIC-IV-2a and PhysioNet-MI
  all  mean over the seven targets of (val - chance) / (best single block's val - chance), chance = 0 for kappa, 0.5 for AUROC:
       each target counts by how much of its best single block's above-chance score a representation reaches
A step of the greedy search adds the block that raises the objective most, and only if it raises it by at least --min-gain
(simpler wins ties). A block a dataset does not have (fs_features.py) is left out of that dataset's runs.
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from fs_common import ALL_TARGETS, CHAIN0, NEW, OLD, TARGETS, available, canon, jobs_for, load, run, save, val_score

ALL = list(TARGETS)
MI = [t for t in TARGETS if TARGETS[t].get('mi')]


def execute(jobs, workers, threads):
    heavy = {'SEED': 0, 'SleepEDF': 1, 'PhysioNet-MI': 2}
    jobs = sorted(set(jobs), key=lambda j: heavy.get(ALL_TARGETS[j[0]]['dataset'], 9))      # long runs first
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda j: run(j[0], j[1], j[2], j[3], j[4], j[5], threads, j[6]), jobs))


def score_table(reps, targets, chain=CHAIN0, norm='none'):
    out = {}
    for r in reps:
        for t in targets:
            try:
                out[(r, t)] = val_score(t, r, chain, norm)
            except FileNotFoundError:
                out[(r, t)] = float('nan')
    return out


def objective(rep, kind, table, ref, targets):
    if kind == 'mi':
        return float(np.mean([table[(rep, t)] for t in MI]))
    return float(np.mean([(table[(rep, t)] - TARGETS[t]['chance']) / (ref[t] - TARGETS[t]['chance']) for t in targets]))


def screen(a):
    kinds = a.kinds.split(',') if a.kinds else list(OLD + NEW)
    targets = a.targets.split(',') if a.targets else ALL
    jobs = [j for k in kinds for t in targets if available(ALL_TARGETS[t]['dataset'], k) for j in jobs_for(t, k, CHAIN0, 'none')]
    print(f'[{time.strftime("%H:%M")}] screen: {len(jobs)} runs', flush=True)
    execute(jobs, a.workers, a.threads)
    old = load('screen.json', {'val': {}})
    for k in kinds:
        for t in targets:
            if available(ALL_TARGETS[t]['dataset'], k):
                old['val'].setdefault(k, {})[t] = val_score(t, k, CHAIN0, 'none')
    old.update(chain=CHAIN0, metric={t: ALL_TARGETS[t]['select'] for t in dict.fromkeys(ALL + targets)})
    save('screen.json', old)
    for k, row in old['val'].items():
        print(f'  {k:6s} ' + '  '.join(f'{t} {v:.4f}' for t, v in row.items()), flush=True)


def ref_scores():
    sc = load('screen.json')['val']
    return {t: max(row[t] for row in sc.values() if t in row) for t in ALL}


def greedy(a):
    targets = MI if a.objective == 'mi' else ALL
    sc = load('screen.json')['val']
    ref = ref_scores()
    pool = a.pool.split(',') if a.pool else list(sc)
    # single blocks first (from the screen; a block missing on a target scores as that target's worst single block)
    worst = {t: min(row[t] for row in sc.values() if t in row) for t in ALL}
    table = {(k, t): sc[k].get(t, worst[t]) for k in pool for t in ALL}
    singles = sorted(pool, key=lambda k: -objective(k, a.objective, table, ref, targets))
    cur = singles[0]
    best = objective(cur, a.objective, table, ref, targets)
    trace = [dict(step=0, rep=cur, objective=best, candidates={k: objective(k, a.objective, table, ref, targets) for k in pool})]
    print(f'[{time.strftime("%H:%M")}] greedy {a.objective}: start {cur} ({best:.4f})', flush=True)
    for step in range(1, a.max_steps + 1):
        cands = [canon(f'{cur}+{k}') for k in pool if k not in cur.split('+')]
        jobs = [j for r in cands for t in targets for j in jobs_for(t, r, CHAIN0, 'none')]
        execute(jobs, a.workers, a.threads)
        table.update(score_table(cands, targets))
        obj = {r: objective(r, a.objective, table, ref, targets) for r in cands}
        top = max(obj, key=obj.get)
        trace.append(dict(step=step, rep=top, objective=obj[top], candidates=obj,
                          per_target={r: {t: table[(r, t)] for t in targets} for r in cands}))
        print(f'[{time.strftime("%H:%M")}] step {step}: best {top} {obj[top]:.4f} (current {cur} {best:.4f})', flush=True)
        for r in sorted(obj, key=obj.get, reverse=True):
            print(f'    {obj[r]:.4f}  {r}', flush=True)
        if obj[top] < best + a.min_gain:
            break
        cur, best = top, obj[top]
        save(f'greedy_{a.objective}.json', dict(objective=a.objective, selected=cur, selected_objective=best, ref=ref, trace=trace))
    save(f'greedy_{a.objective}.json', dict(objective=a.objective, selected=cur, selected_objective=best, ref=ref, trace=trace))
    print(f'selected {cur} ({best:.4f})', flush=True)


CHAINS = ['dft=1;axb=0;proj=lnt;depth=3;trees=500;lr=0.1',          # CHAIN0
          'dft=0.5;axb=1;proj=lnt;depth=3;trees=500;lr=0.1',        # the paper's chain
          'dft=1;axb=1;proj=lnt;depth=3;trees=500;lr=0.1',
          'dft=1;axb=0;proj=lnt+lda;depth=3;trees=500;lr=0.1',
          'dft=1;axb=0;proj=none;depth=3;trees=500;lr=0.1',
          'dft=1;axb=0;proj=lnt;depth=6;trees=1000;lr=0.05']


def chain(a):
    targets = MI if a.objective == 'mi' else ALL
    ref = ref_scores()
    jobs = [j for c in CHAINS for t in targets for j in jobs_for(t, a.feat, c, 'none')]
    execute(jobs, a.workers, a.threads)
    res = {}
    for c in CHAINS:
        tab = score_table([a.feat], targets, c)
        res[c] = dict(objective=objective(a.feat, a.objective, tab, ref, targets), per_target={t: tab[(a.feat, t)] for t in targets})
        print(f'  {res[c]["objective"]:.4f}  {c}', flush=True)
    save(f'chain_{a.objective}_{canon(a.feat)}.json', dict(feat=canon(a.feat), objective=a.objective, chains=res))


def final(a):
    targets = a.targets.split(',') if a.targets else ALL
    jobs = [j for t in targets for j in jobs_for(t, a.feat, a.chain, a.norm, final=True)]
    print(f'[{time.strftime("%H:%M")}] final {a.label}: {len(jobs)} runs', flush=True)
    execute(jobs, a.workers, a.threads)
    reg = load('finals.json', {})
    reg[a.label] = dict(feat=canon(a.feat), chain=a.chain, norm=a.norm, targets=targets)
    save('finals.json', reg)
    print(f'[{time.strftime("%H:%M")}] final {a.label} done', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['screen', 'greedy', 'chain', 'final'])
    ap.add_argument('--targets', default='')
    ap.add_argument('--kinds', default='')
    ap.add_argument('--objective', default='mi', choices=['mi', 'all'])
    ap.add_argument('--pool', default='')
    ap.add_argument('--min-gain', type=float, default=0.005)
    ap.add_argument('--max-steps', type=int, default=4)
    ap.add_argument('--feat', default='')
    ap.add_argument('--chain', default=CHAIN0)
    ap.add_argument('--norm', default='none')
    ap.add_argument('--label', default='')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--threads', type=int, default=3)
    a = ap.parse_args()
    {'screen': screen, 'greedy': greedy, 'chain': chain, 'final': final}[a.cmd](a)
