"""The per-dataset search, nested inside subject K-fold (added 2026-12-03): dDTF-GL+'s per-dataset tuning over the feature search's 14
blocks, chosen inside each outer fold, so that no configuration is ever chosen on a subject it is tested on (the per-dataset sets of
fs_perds.py were chosen on the fixed splits' validation subjects, some of whom are K-fold test subjects).

For one target and one outer fold k of tools/folds/<dataset>.json (kfold):
  inner CV   the outer fold's training and validation subjects, dealt into --inner-k groups (methods/ddtf-gl/code/protocols.py
             nested(): pinned RNG, by class where every subject has one class); inner fold j trains on the other groups and predicts
             group j. A configuration's score is the pipeline's checkpoint metric (kappa; AUROC on Mumtaz2016 and MentalArithmetic) on
             the inner predictions pooled over the groups, seed 0; its log loss breaks ties.
  search     fs_perds.py's: greedy forward selection over every block the dataset has, with the fixed chain CHAIN0 (step 0 the best
             single block; each step adds the block that raises the score most, by at least --min-gain; candidates within TIE of the
             best are tied and the lowest log loss wins), then dDTF-GL+'s chain stages (projections, counts, classifier; a candidate
             replaces the chain only with a strictly higher score).
  three selections from one search (added 2026-12-04, at the user's request, to test whether more blocks help):
             strict  ddtf-gl-nested      the path's prefix while every step gained >= --min-gain (0.005, fs_perds.py's rule)
             loose   ddtf-gl-nested-g0   the whole path: blocks added while they raise the inner score at all (<= --max-steps)
             all     ddtf-gl-nested-all  every block the dataset has, no block selection (the chain's DFT stage picks numbers)
             each gets its own chain stages, then:
  final      the selected blocks and chain trained on the outer fold's training subjects and scored on its test subjects with every
             model's K-fold seeds (0-2; Sleep-EDF-78 0; STEW 0-4): $FS_RUNS/<target>/cv/<target>__kfold__fold<k>__<model>__s<seed>/
             (the names tools/folds/collect.py reads); a selection identical to an earlier one copies its final runs
SEED and SEED-V search runs train on every 4th window (--sub, as their fixed-split searches); the final runs train on all.

  python fs_nested.py --target T --outer K [--inner-k 3] [--workers 6] [--threads 4] [--sub N] [--min-gain 0.005] [--max-steps 6]
Writes $FS_RESULTS/nested/<target>__fold<K>.json: every step's candidates, scores and log losses, the chain stages, the selection and
the final runs. Inner runs: $FS_RUNS/<target>/nested/fold<K>/<config id>__inner<j>__s0/. Re-running skips every run that exists.
"""
import argparse
import json
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.metrics import cohen_kappa_score, log_loss, roc_auc_score

from fs_common import ALL_TARGETS, CHAIN0, NEW, OLD, RESULTS, RUNS, available, canon, chain_str, cid, run
from fs_cv import cv_dir
from fs_perds import BASE, STAGES, TIE

MODELS = {'strict': 'ddtf-gl-nested', 'loose': 'ddtf-gl-nested-g0', 'all': 'ddtf-gl-nested-all'}
BIG = 10          # a configuration with this many blocks or more runs alone (2026-12-07: the all-blocks runs on PhysioNet-MI and SEED
                  # need more memory than the other workers leave; scheduling only, the runs themselves are unchanged)
_BIG = threading.Semaphore(1)


def run_sized(target, feat, *args):
    if len(feat.split('+')) < BIG:
        return run(target, feat, *args)
    with _BIG:
        return run(target, feat, *args)


def inner_dir(target, k, feat, chain, j):
    return os.path.join(RUNS, target, 'nested', f'fold{k:03d}', f'{cid(feat, chain, "none")}__inner{j}__s0')


def kfold_seeds(target):
    ds = ALL_TARGETS[target]['dataset']
    return [0] if ds == 'SleepEDF' else list(range(5)) if ds == 'STEW' else [0, 1, 2]


class Search:
    def __init__(self, a):
        self.a, self.t = a, ALL_TARGETS[a.target]
        self.pool = ThreadPoolExecutor(a.workers)
        self.out_path = os.path.join(RESULTS, 'nested', f'{a.target}__fold{a.outer:03d}.json')
        os.makedirs(os.path.dirname(self.out_path), exist_ok=True)
        self.out = dict(target=a.target, outer_fold=a.outer, inner_k=a.inner_k, metric=self.t['select'], min_gain=a.min_gain, tie=TIE,
                        sub=a.sub, started=time.strftime('%Y-%m-%dT%H:%M:%S'), trace=[])

    def log(self, msg):
        print(f'[{time.strftime("%H:%M:%S")}] {self.a.target} fold {self.a.outer}: {msg}', flush=True)

    def dump(self):
        json.dump(self.out, open(self.out_path + '.tmp', 'w'), indent=1)
        os.replace(self.out_path + '.tmp', self.out_path)

    def evaluate(self, pairs):
        """Run every (blocks, chain) on the inner folds; {pair: (score, log loss)}, (None, None) for a failed run."""
        a = self.a
        futs = [self.pool.submit(run_sized, a.target, f, c, 'none', a.outer, 0, a.threads, True, f'nested:{a.inner_k}:{j}',
                                 inner_dir(a.target, a.outer, f, c, j), a.sub) for f, c in pairs for j in range(a.inner_k)]
        for fu in futs:
            fu.result()
        res = {}
        for f, c in pairs:
            try:
                ys, ps, qs = [], [], []
                for j in range(a.inner_k):
                    z = np.load(os.path.join(inner_dir(a.target, a.outer, f, c, j), 'test_preds.npz'))
                    ys.append(z['y_val'].astype(int)), ps.append(z['pred_val'].astype(int)), qs.append(z['proba_val'].astype(float))
                y, p, q = np.concatenate(ys), np.concatenate(ps), np.concatenate(qs)
                v = roc_auc_score(y, q[:, 1]) if self.t['select'] == 'roc_auc' else cohen_kappa_score(y, p)
                q = np.clip(q, 1e-7, 1)
                res[(f, c)] = (float(v), float(log_loss(y, q / q.sum(1, keepdims=True), labels=list(range(q.shape[1])))))
            except (FileNotFoundError, KeyError, ValueError) as e:
                self.log(f'no score for {f} {c}: {e!r}')
                res[(f, c)] = (None, None)
        return res

    @staticmethod
    def pick(res, floor=None):
        ok = {r: v for r, v in res.items() if v[0] is not None and (floor is None or v[0] >= floor)}
        if not ok:
            return None
        top = max(v[0] for v in ok.values())
        return min((r for r, v in ok.items() if v[0] >= top - TIE), key=lambda r: (ok[r][1], len(r[0].split('+')), r[0]))

    def blocks(self):
        """Greedy forward selection with no threshold: a block is added while it raises the inner score at all (up to --max-steps);
        the path of accepted steps gives the 0.005 selection (its prefix while every step gained >= --min-gain) and the loose one."""
        ds = self.t['dataset']
        bl = [k for k in OLD + NEW if available(ds, k)]
        self.out['blocks'] = bl
        res = self.evaluate([(k, CHAIN0) for k in bl])
        cur = self.pick(res)
        best = res[cur][0]
        self.out['trace'].append(dict(step=0, rep=cur[0], score=best, candidates={f: v[0] for (f, _), v in res.items()},
                                      logloss={f: v[1] for (f, _), v in res.items()}))
        self.dump()
        self.log(f'step 0: {cur[0]} {best:.4f}')
        cur, path = cur[0], [(cur[0], best)]
        for step in range(1, self.a.max_steps + 1):
            cands = [canon(f'{cur}+{k}') for k in bl if k not in cur.split('+')]
            if not cands:
                break
            res = self.evaluate([(f, CHAIN0) for f in cands])
            top = self.pick(res, best + 1e-12)
            self.out['trace'].append(dict(step=step, rep=None if top is None else top[0], score=None if top is None else res[top][0],
                                          candidates={f: v[0] for (f, _), v in res.items()}, logloss={f: v[1] for (f, _), v in res.items()}))
            self.dump()
            if top is None:
                self.log(f'step {step}: no block raises the score; path ends at {cur} {best:.4f}')
                break
            cur, best = top[0], res[top][0]
            path.append((cur, best))
            self.log(f'step {step}: {cur} {best:.4f}')
        strict = [path[0]]
        for rep, v in path[1:]:
            if v - strict[-1][1] < self.a.min_gain:
                break
            strict.append((rep, v))
        allb = canon('+'.join(bl))
        v_all = self.evaluate([(allb, CHAIN0)])[(allb, CHAIN0)][0]
        sel = {'strict': strict[-1], 'loose': path[-1], 'all': (allb, v_all)}
        self.out['path'] = [dict(blocks=r, score=v) for r, v in path]
        self.out['selections'] = {k: dict(model=MODELS[k], blocks=r, block_score=v) for k, (r, v) in sel.items()}
        self.dump()
        return sel

    def chain(self, label, cur, best):
        c, cs = dict(BASE), best
        stages = []
        for name, gen in STAGES:
            cands = gen(c)
            chains = [chain_str(x) for x in cands]
            res = self.evaluate([(cur, ch) for ch in chains])
            for x, ch in zip(cands, chains):                          # tune.py's rule
                v = res[(cur, ch)][0]
                if v is not None and cs is not None and v > cs + 1e-12 and ch != chain_str(c):
                    c, cs = x, v
            stages.append(dict(stage=name, candidates={ch: res[(cur, ch)][0] for ch in chains}, selected=chain_str(c), score=cs))
            self.out['selections'][label].update(chain_stages=stages, chain=chain_str(c), chain_score=cs)
            self.dump()
            self.log(f'{label}: chain stage {name}: {chain_str(c)} {cs if cs is None else round(cs, 4)}')
        return chain_str(c)

    def final(self, label, cur, chain, done_by):
        """Final runs of one selection; a selection identical to one already run (same blocks and chain) copies its runs."""
        a = self.a
        seeds = kfold_seeds(a.target)
        twin = done_by.get((cur, chain))
        for s in seeds:
            dst = cv_dir(a.target, MODELS[label], a.outer, s)
            if twin and not os.path.exists(os.path.join(dst, 'metrics.json')):
                src = cv_dir(a.target, MODELS[twin], a.outer, s)
                os.makedirs(dst, exist_ok=True)
                for f in ('metrics.json', 'test_preds.npz', 'log.txt'):
                    if os.path.exists(os.path.join(src, f)):
                        shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
                open(os.path.join(dst, 'source.txt'), 'w').write(f'same blocks and chain as {MODELS[twin]}: {src}\n')
        if not twin:
            futs = [self.pool.submit(run_sized, a.target, cur, chain, 'none', a.outer, s, a.threads, True, 'kfold',
                                     cv_dir(a.target, MODELS[label], a.outer, s)) for s in seeds]
            for fu in futs:
                fu.result()
            done_by[(cur, chain)] = label
        ok = [s for s in seeds if os.path.exists(os.path.join(cv_dir(a.target, MODELS[label], a.outer, s), 'metrics.json'))]
        self.out['selections'][label].update(final_seeds=ok, same_as=MODELS[twin] if twin else None)
        self.dump()
        self.log(f'{label}: final runs, seeds {ok}' + (f' (copied from {MODELS[twin]})' if twin else ''))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', required=True, choices=list(ALL_TARGETS))
    ap.add_argument('--outer', type=int, required=True)
    ap.add_argument('--inner-k', type=int, default=3)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--sub', type=int, default=None, help='search runs train on every sub-th window (default: 4 on SEED / SEED-V)')
    ap.add_argument('--min-gain', type=float, default=0.005)
    ap.add_argument('--max-steps', type=int, default=6)
    a = ap.parse_args()
    if a.sub is None:
        a.sub = 4 if ALL_TARGETS[a.target]['dataset'] in ('SEED', 'SEED-V') else 1
    s = Search(a)
    sel = s.blocks()
    done_by = {}
    for label in ('strict', 'loose', 'all'):
        cur, best = sel[label]
        chain = s.chain(label, cur, best)
        s.final(label, cur, chain, done_by)
    s.out['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    s.dump()


if __name__ == '__main__':
    main()
