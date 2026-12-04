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
  final      the selected blocks and chain trained on the outer fold's training subjects and scored on its test subjects with every
             model's K-fold seeds (0-2; Sleep-EDF-78 0; STEW 0-4), as model ddtf-gl-nested:
             $FS_RUNS/<target>/cv/<target>__kfold__fold<k>__ddtf-gl-nested__s<seed>/ (the names tools/folds/collect.py reads)
SEED and SEED-V search runs train on every 4th window (--sub, as their fixed-split searches); the final runs train on all.

  python fs_nested.py --target T --outer K [--inner-k 3] [--workers 6] [--threads 4] [--sub N] [--min-gain 0.005] [--max-steps 6]
Writes $FS_RESULTS/nested/<target>__fold<K>.json: every step's candidates, scores and log losses, the chain stages, the selection and
the final runs. Inner runs: $FS_RUNS/<target>/nested/fold<K>/<config id>__inner<j>__s0/. Re-running skips every run that exists.
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.metrics import cohen_kappa_score, log_loss, roc_auc_score

from fs_common import ALL_TARGETS, CHAIN0, NEW, OLD, RESULTS, RUNS, available, canon, chain_str, cid, run
from fs_cv import cv_dir
from fs_perds import BASE, STAGES, TIE

MODEL = 'ddtf-gl-nested'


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
        futs = [self.pool.submit(run, a.target, f, c, 'none', a.outer, 0, a.threads, True, f'nested:{a.inner_k}:{j}',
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
        ds = self.t['dataset']
        bl = [k for k in OLD + NEW if available(ds, k)]
        self.out['blocks'] = bl
        res = self.evaluate([(k, CHAIN0) for k in bl])
        cur = self.pick(res)
        best = res[cur][0]
        self.out['trace'].append(dict(step=0, rep=cur[0], score=best, candidates={f: v[0] for (f, _), v in res.items()},
                                      logloss={f: v[1] for (f, _), v in res.items()}))
        self.out.update(selected=cur[0], selected_score=best)
        self.dump()
        self.log(f'step 0: {cur[0]} {best:.4f}')
        cur = cur[0]
        for step in range(1, self.a.max_steps + 1):
            cands = [canon(f'{cur}+{k}') for k in bl if k not in cur.split('+')]
            if not cands:
                break
            res = self.evaluate([(f, CHAIN0) for f in cands])
            top = self.pick(res, best + self.a.min_gain)
            self.out['trace'].append(dict(step=step, rep=None if top is None else top[0], score=None if top is None else res[top][0],
                                          candidates={f: v[0] for (f, _), v in res.items()}, logloss={f: v[1] for (f, _), v in res.items()}))
            if top is None:
                self.dump()
                self.log(f'step {step}: no block adds {self.a.min_gain}; selected {cur} {best:.4f}')
                break
            cur, best = top[0], res[top][0]
            self.out.update(selected=cur, selected_score=best)
            self.dump()
            self.log(f'step {step}: {cur} {best:.4f}')
        return cur, best

    def chain(self, cur, best):
        c, cs = dict(BASE), best
        self.out['chain_stages'] = []
        for name, gen in STAGES:
            cands = gen(c)
            chains = [chain_str(x) for x in cands]
            res = self.evaluate([(cur, ch) for ch in chains])
            for x, ch in zip(cands, chains):                          # tune.py's rule
                v = res[(cur, ch)][0]
                if v is not None and v > cs + 1e-12 and ch != chain_str(c):
                    c, cs = x, v
            self.out['chain_stages'].append(dict(stage=name, candidates={ch: res[(cur, ch)][0] for ch in chains}, selected=chain_str(c),
                                                 score=cs))
            self.out.update(chain=chain_str(c), chain_score=cs)
            self.dump()
            self.log(f'chain stage {name}: {chain_str(c)} {cs:.4f}')
        return chain_str(c)

    def final(self, cur, chain):
        a = self.a
        seeds = kfold_seeds(a.target)
        futs = [self.pool.submit(run, a.target, cur, chain, 'none', a.outer, s, a.threads, True, 'kfold', cv_dir(a.target, MODEL, a.outer, s))
                for s in seeds]
        for fu in futs:
            fu.result()
        done = [s for s in seeds if os.path.exists(os.path.join(cv_dir(a.target, MODEL, a.outer, s), 'metrics.json'))]
        self.out.update(final_seeds=done, finished=time.strftime('%Y-%m-%dT%H:%M:%S'))
        self.dump()
        self.log(f'final runs: seeds {done}')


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
    cur, best = s.blocks()
    chain = s.chain(cur, best)
    s.final(cur, chain)


if __name__ == '__main__':
    main()
