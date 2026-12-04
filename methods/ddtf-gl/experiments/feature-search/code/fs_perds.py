"""The per-dataset feature search: for each target its own greedy forward selection over all 14 blocks (validation only, the fixed
chain CHAIN0), then dDTF-GL+'s chain stages on the selected blocks (tune.py: projections, counts, classifier), then seeds 0-4 of
both: pd_feat_<target> (the selected blocks, CHAIN0) and pd_full_<target> (the selected blocks and the selected chain).

  python fs_perds.py [--targets T1,T2] [--workers 5] [--seed-workers 1] [--threads 3] [--min-gain 0.005] [--max-steps 6]
  FS_MEM_MARGIN_GB=24: a run starts only when its memory estimate + 24 GB is free (fs_common.est_gb); the server is shared

Blocks: every block the target has a screen score for (fs_search.py screen). Greedy: step 0 is the best single block; each step adds
the block that raises the target's validation score (the pipeline's checkpoint metric, as in the other searches) most, and only by
at least --min-gain (simpler wins ties). Candidates within TIE of a step's best are tied, and the one with the lowest validation log
loss wins (Mumtaz2016's validation AUROC is 1.000 for many candidates). Chain stages: as tune.py, each starting from the best chain
so far; a candidate replaces it only with a strictly higher validation score. Runs that already exist (the shared searches) are
reused. Every target runs at once on one shared pool of --workers runs. Writes results/perds_<target>.json and registers the final
runs in results/finals.json.
"""
import argparse
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from fs_common import ALL_TARGETS, CHAIN0, NEW, OLD, TARGETS, canon, chain_str, jobs_for, load, run, run_dir, save, val_logloss, val_score

TIE = 1e-3
BASE = dict(dft=1.0, axb=False, proj=('lnt',), depth=3, trees=500, lr=0.1)
assert chain_str(BASE) == CHAIN0
STAGES = [('projections', lambda b: [dict(b, proj=tuple(p.split('+'))) for p in
                                     ('lnt', 'lnt+lda', 'lnt+lda+svml', 'lnt+lda+svml+svmr', 'lda+svml+svmr')]),
          ('counts', lambda b: [dict(b, dft=d, axb=a) for d in (0.1, 0.25, 0.5, 1.0) for a in (True, False)]),
          ('classifier', lambda b: [dict(b, depth=d, trees=n, lr=r) for d, n, r in ((3, 500, 0.1), (6, 500, 0.1), (3, 1000, 0.05),
                                                                                    (6, 1000, 0.05))])]
LOCK = threading.Lock()


QUIET = False


def log(target, msg):
    if QUIET:
        return
    print(f'[{time.strftime("%m-%d %H:%M")}] {target}: {msg}', flush=True)


def run_all(pool, jobs, threads):
    """Runs that already exist are not queued (they would wait behind other targets' long runs for nothing)."""
    jobs = [j for j in jobs if not os.path.exists(os.path.join(run_dir(j[0], j[1], j[2], j[3], j[4], j[5], j[6]), 'metrics.json'))]
    futs = [pool.submit(run, j[0], j[1], j[2], j[3], j[4], j[5], threads, j[6]) for j in jobs]
    for f in futs:
        f.result()


def scores(target, reps, chain=CHAIN0):
    s, ll = {}, {}
    for r in reps:
        try:
            s[r], ll[r] = val_score(target, r, chain, 'none'), val_logloss(target, r, chain, 'none')
        except (FileNotFoundError, KeyError, ValueError) as e:      # a failed run: left out of the step
            log(target, f'no score for {r} ({chain}): {e!r}')
            s[r], ll[r] = None, None
    return s, ll


def pick(s, ll, floor=None):
    ok = {r: v for r, v in s.items() if v is not None and (floor is None or v >= floor)}
    if not ok:
        return None
    top = max(ok.values())
    return min((r for r, v in ok.items() if v >= top - TIE), key=lambda r: (ll[r], len(r.split('+')), r))


def pipeline(target, runner, a):
    """runner(jobs) runs the jobs (fs_collect.py replays with a runner that runs nothing: every run exists)."""
    t = ALL_TARGETS[target]
    sc = load('screen.json')['val']
    blocks = [k for k in OLD + NEW if target in sc.get(k, {})]
    out = dict(target=target, metric=t['select'], seeds=t['seeds'], min_gain=a.min_gain, tie=TIE, blocks=blocks, trace=[])

    def dump():
        with LOCK:
            save(f'perds_{target}.json', out)

    # ---- greedy forward selection of blocks, chain CHAIN0
    s, ll = scores(target, blocks)
    cur = pick(s, ll)
    best = s[cur]
    out['trace'].append(dict(step=0, rep=cur, score=best, candidates=s, logloss=ll))
    out.update(selected=cur, selected_score=best)
    dump()
    log(target, f'step 0: {cur} {best:.4f}')
    for step in range(1, a.max_steps + 1):
        cands = [canon(f'{cur}+{k}') for k in blocks if k not in cur.split('+')]
        if not cands:
            break
        runner([j for r in cands for j in jobs_for(target, r, CHAIN0, 'none')])
        s, ll = scores(target, cands)
        top = pick(s, ll, best + a.min_gain)
        out['trace'].append(dict(step=step, rep=top, score=None if top is None else s[top], candidates=s, logloss=ll))
        if top is None:
            done = {r: v for r, v in s.items() if v is not None}
            log(target, f'step {step}: no block adds {a.min_gain} (best {max(done, key=done.get)} {max(done.values()):.4f}); '
                        f'selected {cur} {best:.4f}')
            dump()
            break
        cur, best = top, s[top]
        out.update(selected=cur, selected_score=best)
        dump()
        log(target, f'step {step}: {cur} {best:.4f}')

    # ---- dDTF-GL+'s chain stages on the selected blocks
    c, cs = dict(BASE), best
    out['chain_stages'] = []
    for name, gen in STAGES:
        cands = gen(c)
        chains = [chain_str(x) for x in cands]
        runner([j for ch in chains for j in jobs_for(target, cur, ch, 'none')])
        table = []
        for x, ch in zip(cands, chains):
            try:
                v = val_score(target, cur, ch, 'none')
            except (FileNotFoundError, KeyError, ValueError) as e:
                log(target, f'no score for {ch}: {e!r}')
                v = None
            table.append((ch, v, x))
        for ch, v, x in table:                                    # tune.py's rule
            if v is not None and v > cs + 1e-12 and ch != chain_str(c):
                c, cs = x, v
        out['chain_stages'].append(dict(stage=name, candidates={ch: v for ch, v, _ in table}, selected=chain_str(c), score=cs))
        out.update(chain=chain_str(c), chain_score=cs)
        dump()
        log(target, f'chain stage {name}: {chain_str(c)} {cs:.4f}')

    # ---- final runs, seeds 0-4: the selected blocks with CHAIN0, and with the selected chain
    with LOCK:
        reg = load('finals.json', {})
        reg[f'pd_feat_{target}'] = dict(feat=canon(cur), chain=CHAIN0, norm='none', targets=[target])
        reg[f'pd_full_{target}'] = dict(feat=canon(cur), chain=chain_str(c), norm='none', targets=[target])
        save('finals.json', reg)
    runner(jobs_for(target, cur, CHAIN0, 'none', final=True) + jobs_for(target, cur, chain_str(c), 'none', final=True))
    out['finals_done'] = True
    dump()
    log(target, 'final runs done')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--targets', default='')
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--seed-workers', type=int, default=1)
    ap.add_argument('--threads', type=int, default=3)
    ap.add_argument('--min-gain', type=float, default=0.005)
    ap.add_argument('--max-steps', type=int, default=6)
    a = ap.parse_args()
    heavy = ['SleepEDF', 'SEED', 'PhysioNet-MI']                    # long runs first in the shared queue
    targets = a.targets.split(',') if a.targets else sorted(TARGETS, key=lambda k: heavy.index(k) if k in heavy else 9)
    # SEED's runs (17-38 GB each) get their own pool, so one waiting for memory (FS_MEM_MARGIN_GB) never holds up the others
    pools = {'SEED': ThreadPoolExecutor(a.seed_workers)}
    shared = ThreadPoolExecutor(a.workers)
    threads = [threading.Thread(target=pipeline, args=(tg, lambda jobs, p=pools.get(tg, shared): run_all(p, jobs, a.threads), a), name=tg)
               for tg in targets]
    for th in threads:
        th.start()
        time.sleep(2)
    for th in threads:
        th.join()
    print(f'[{time.strftime("%m-%d %H:%M")}] all targets done', flush=True)


if __name__ == '__main__':
    main()
