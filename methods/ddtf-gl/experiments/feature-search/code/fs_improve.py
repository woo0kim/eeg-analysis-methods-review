"""The per-dataset set, extended (added 2026-12-04, asked for by the user for the datasets where the per-dataset set ranks below the top
three under subject K-fold: BCI-IV-2a, Sleep-EDF-78; PhysioNet-MI and MentalArithmetic, third): new raw blocks (fs_features.py KINDS2)
and generated features (fs_gen.py) added to the per-dataset set, the extension chosen inside each K-fold fold.

Candidates, fixed before any run: the per-dataset set's blocks and chain (results/finals.json pd_full_<target>), plus
  motor imagery, MentalArithmetic   base | +ts | +csp | +ts+csp | +wpli | +ent | +ts+csp+wpli+ent
  Sleep-EDF-78                      base | +ctx1 | +ctx2 | +hmm | +ctx2+hmm | +ent | +ent+ctx2+hmm
  (ts, csp: tangent-space and filter-bank CSP features of the band covariances; wpli: phase coupling of every channel pair; ent:
  entropy, fractal and 1/f numbers per channel; ctx<K>: the K epochs before and after, inside the 20-epoch sequence the sleep networks
  see; hmm: sequence smoothing of the probabilities. Sleep-EDF-78's two bipolar channels give no use to the cross-channel ones.)

For one target and outer fold k:
  inner   every candidate on fs_nested.py's inner folds (protocols.nested: the fold's training and validation subjects dealt into 3
          groups; seed 0); a candidate's score is the pipeline's checkpoint metric on the inner predictions pooled over the groups
          (kappa; AUROC on MentalArithmetic); candidates within TIE (0.001) of the best are tied and the lowest log loss wins
  final   every candidate on the outer fold with the K-fold seeds: $FS_RUNS/<t>/improve/fold<k>/<candidate>__s<seed>/ (the base's
          runs are the per-dataset set's K-fold runs, copied); the selected candidate's runs are copied to
          $FS_RUNS/<t>/cv/<t>__kfold__fold<k>__ddtf-gl-pdx__s<seed>/ (model ddtf-gl-pdx, tools/folds/collect.py); the other candidates'
          test scores are an ablation, never a selection
No test subject of a fold is used to choose its candidate. The per-dataset set's own blocks and chain were chosen on the fixed splits'
validation subjects (fs_perds.py), as for the per-dataset set itself.

  python fs_improve.py --target T --outer K [--workers 6] [--threads 4]
Writes $FS_RESULTS/improve/<target>__fold<K>.json. Re-running skips every run that exists.
"""
import argparse
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.metrics import cohen_kappa_score, log_loss, roc_auc_score

from fs_common import ALL_TARGETS, RESULTS, RUNS, canon, run
from fs_cv import cv_dir
from fs_nested import kfold_seeds
from fs_perds import TIE

MODEL = 'ddtf-gl-pdx'
INNER_K = 3
CANDS = {
    'mi': [('base', [], []), ('ts', [], ['ts']), ('csp', [], ['csp']), ('ts+csp', [], ['ts', 'csp']), ('wpli', ['wpli'], []),
           ('ent', ['ent'], []), ('ts+csp+wpli+ent', ['wpli', 'ent'], ['ts', 'csp'])],
    'sleep': [('base', [], []), ('ctx1', [], ['ctx1']), ('ctx2', [], ['ctx2']), ('hmm', [], ['hmm']), ('ctx2+hmm', [], ['ctx2', 'hmm']),
              ('ent', ['ent'], []), ('ent+ctx2+hmm', ['ent'], ['ctx2', 'hmm'])],
}
TARGETS = {'BCIC-IV-2a': 'mi', 'PhysioNet-MI': 'mi', 'MentalArithmetic': 'mi', 'SleepEDF': 'sleep'}
FILES = ('metrics.json', 'test_preds.npz', 'log.txt')


def pd_config(target):
    fin = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../results/finals.json')))[f'pd_full_{target}']
    return fin['feat'], fin['chain']


def copy_run(src, dst, note):
    os.makedirs(dst, exist_ok=True)
    for f in FILES:
        if os.path.exists(os.path.join(src, f)):
            shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
    open(os.path.join(dst, 'source.txt'), 'w').write(note + '\n')


class Improve:
    def __init__(self, a):
        self.a, self.t = a, ALL_TARGETS[a.target]
        self.feat, self.chain = pd_config(a.target)
        self.cands = CANDS[TARGETS[a.target]]
        self.root = os.path.join(RUNS, a.target, 'improve', f'fold{a.outer:03d}')
        self.pool = ThreadPoolExecutor(a.workers)
        self.out_path = os.path.join(RESULTS, 'improve', f'{a.target}__fold{a.outer:03d}.json')
        os.makedirs(os.path.dirname(self.out_path), exist_ok=True)
        self.out = dict(target=a.target, outer_fold=a.outer, inner_k=INNER_K, metric=self.t['select'], tie=TIE, base_blocks=self.feat,
                        chain=self.chain, candidates=[dict(name=n, add_blocks=b, gen=g) for n, b, g in self.cands],
                        started=time.strftime('%Y-%m-%dT%H:%M:%S'))

    def log(self, msg):
        print(f'[{time.strftime("%H:%M:%S")}] {self.a.target} fold {self.a.outer}: {msg}', flush=True)

    def dump(self):
        json.dump(self.out, open(self.out_path + '.tmp', 'w'), indent=1)
        os.replace(self.out_path + '.tmp', self.out_path)

    def launch(self, cand, protocol, out, seed):
        _, blocks, gens = cand
        return self.pool.submit(run, self.a.target, canon('+'.join([self.feat] + blocks)), self.chain, 'none', self.a.outer, seed,
                                self.a.threads, True, protocol, out, None, ','.join(gens) or None)

    def inner(self):
        futs = [self.launch(c, f'nested:{INNER_K}:{j}', os.path.join(self.root, f'{c[0]}__inner{j}__s0'), 0)
                for c in self.cands for j in range(INNER_K)]
        for fu in futs:
            fu.result()
        res = {}
        for name, _, _ in self.cands:
            try:
                ys, ps, qs = [], [], []
                for j in range(INNER_K):
                    z = np.load(os.path.join(self.root, f'{name}__inner{j}__s0', 'test_preds.npz'))
                    ys.append(z['y_val'].astype(int)), ps.append(z['pred_val'].astype(int)), qs.append(z['proba_val'].astype(float))
                y, p, q = np.concatenate(ys), np.concatenate(ps), np.concatenate(qs)
                v = roc_auc_score(y, q[:, 1]) if self.t['select'] == 'roc_auc' else cohen_kappa_score(y, p)
                q = np.clip(q, 1e-7, 1)
                res[name] = (float(v), float(log_loss(y, q / q.sum(1, keepdims=True), labels=list(range(q.shape[1])))))
            except (FileNotFoundError, KeyError, ValueError) as e:
                self.log(f'no inner score for {name}: {e!r}')
                res[name] = (None, None)
        ok = {n: v for n, v in res.items() if v[0] is not None}
        top = max(v[0] for v in ok.values())
        order = [n for n, _, _ in self.cands]
        sel = min((n for n, v in ok.items() if v[0] >= top - TIE), key=lambda n: (ok[n][1], order.index(n)))
        self.out.update(inner={n: dict(score=v[0], logloss=v[1]) for n, v in res.items()}, selected=sel)
        self.dump()
        self.log('inner: ' + ', '.join(f'{n} {v[0]:.4f}' for n, v in ok.items()) + f' -> {sel}')
        return sel

    def final(self, sel):
        seeds = kfold_seeds(self.a.target)
        futs = []
        for c in self.cands:
            for s in seeds:
                out = os.path.join(self.root, f'{c[0]}__s{s}')
                if c[0] == 'base' and not os.path.exists(os.path.join(out, 'metrics.json')):
                    src = cv_dir(self.a.target, 'ddtf-gl-pd', self.a.outer, s)
                    if os.path.exists(os.path.join(src, 'metrics.json')):
                        copy_run(src, out, f'the per-dataset set\'s K-fold run (same blocks, chain and seed): {src}')
                        continue
                futs.append(self.launch(c, 'kfold', out, s))
        for fu in futs:
            fu.result()
        fin = {}
        for c in self.cands:
            fin[c[0]] = {}
            for s in seeds:
                f = os.path.join(self.root, f'{c[0]}__s{s}', 'metrics.json')
                if os.path.exists(f):
                    m = json.load(open(f))
                    fin[c[0]][s] = {k: m['test'].get(k) for k in ('balanced_acc', 'kappa', 'accuracy', 'roc_auc') if k in m['test']}
        for s in seeds:
            src = os.path.join(self.root, f'{sel}__s{s}')
            if os.path.exists(os.path.join(src, 'metrics.json')):
                copy_run(src, cv_dir(self.a.target, MODEL, self.a.outer, s), f'candidate {sel}, chosen by inner CV on the fold\'s '
                         f'non-test subjects: {src}')
        self.out.update(final=fin, finished=time.strftime('%Y-%m-%dT%H:%M:%S'))
        self.dump()
        self.log(f'final runs done; {MODEL} = {sel}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', required=True, choices=list(TARGETS))
    ap.add_argument('--outer', type=int, required=True)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args()
    s = Improve(a)
    s.final(s.inner())


if __name__ == '__main__':
    main()
