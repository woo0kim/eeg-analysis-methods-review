"""Improving the dDTF-GL settings below the top three, second round (added 2026-12-08 at the user's request, after the extension
fs_improve.py and the XGBoost tuning fs_xgb.py left BCI-IV-2a and Sleep-EDF-78 fifth alone with the other methods):
  1  the final models train on the fold's training and validation subjects (fs_run.py --trainval): the configuration is fixed and
     no epoch or iteration is chosen, so the validation subjects are not needed for selection (the networks use theirs to choose
     their epoch)
  2  Sleep-EDF-78: a second stage over the 20-epoch sequence the sleep networks see (fs_gen.py stk10: the chain's class
     probabilities of the 10 epochs before and after each epoch, classified by a second XGBoost fitted out-of-fold)
  3  sleep-staging bands (fs_features.py slb: slow waves, sigma / spindles, alpha, spectral edge) on Sleep-EDF-78; their
     motor-imagery counterpart (mib: narrow mu / beta bands and the ERD time course) on BCI-IV-2a
  4  (added the same day, at the user's request, before any result of 1-3 was read) features from the physiology of each task:
     slp (the AASM rules: slow-wave duration over 75 uV, K-complexes, spindle detection, alpha vs theta, eye movements, sharp
     transients, low-amplitude mixed frequency) on Sleep-EDF-78; mip (small Laplacians at C3 / C1 / Cz / C2 / C4 / FCz / CPz, each
     trial's mu and beta peak, hand / feet / tongue contrasts) on BCI-IV-2a; designed from the scoring rules and the literature and
     tested on synthetic signals, not fitted to labels

Round 3 (--round 3, added the same day at the user's request, after reading what the methods ranked above dDTF-GL do on
BCI-IV-2a; models ddtf-gl-pdx3, runs under improve3/):
  5  tcsp (fs_gen.py): filter-bank CSP with time resolution, as EEGNet / EEG Conformer learn spatial filters per frequency band and
     pool power over short steps: the filters fitted on the run's training subjects, applied to 1-s band covariances stepped 0.5 s
  6  crop5 (fs_run.py --crops 5), as ATCNet's sliding windows: the per-dataset set's blocks on 5 overlapping 3-s sub-windows of each
     trial; every sub-window trains, the 5 predictions of a test trial are averaged
  BCI-IV-2a     base | +tcsp | crop5

Round 4 (--round 4, added 2026-12-10 at the user's request, from BCI-IV-2a's characteristics and what EEGNet / EEG Conformer /
ATCNet share; model ddtf-gl-pdx4, runs under improve4/):
  7  xdn (fs_gen.py): xDAWN spatial filters on the time-locked waveform (erp block, 0.5-12 Hz at 25 Hz), fitted on the run's training
     subjects; filtered time courses and correlations with each class's template (cross-fitted by subject for training windows)
  8  mirror (fs_run.py --mirror): the left-right mirrored training windows added with the hand labels swapped (5 training subjects per
     fold; more subjects were the only thing that helped). The networks' shared trainer used no augmentation: reported as such
  9  lda (gl_plus clf=lda): shrinkage LDA instead of XGBoost as the final classifier, on the same chain output
  BCI-IV-2a     base | +xdn | mirror | +xdn mirror | lda

Candidates, fixed before any run, on the per-dataset set's blocks and chain (results/finals.json pd_full_<target>); on Sleep-EDF-78
with the +/-2-epoch context (ctx2) that every fold of the extension chose:
  BCI-IV-2a     base | +mib | +mip | +mib+mip
  Sleep-EDF-78  base | +slb | +slp | +slb+slp | +stk10 | +slb+slp+stk10

For one target and outer fold k:
  inner   every candidate on fs_nested.py's inner folds (the fold's training and validation subjects in 3 groups; seed 0); score: the
          pipeline's checkpoint metric (kappa) on the inner predictions pooled over the groups; candidates within TIE (0.001) of the
          best are tied and the lowest log loss wins. The base's inner runs are fs_improve.py's (same blocks, chain, context, seed),
          copied
  final   every candidate on the outer fold with the K-fold seeds, twice: trained on the training subjects only, as every network
          trains (<candidate>__s<seed>; the base's are its existing K-fold runs, copied), and on the training and validation
          subjects (<candidate>__tv__s<seed>), both under $FS_RUNS/<t>/improve2/fold<k>/. The chosen candidate's runs are model
          ddtf-gl-pdx2 (training subjects only: the same training data as the networks) and ddtf-gl-pdx2-tv (item 1 added)
          ($FS_RUNS/<t>/cv/<t>__kfold__fold<k>__<model>__s<seed>/, tools/folds/collect.py); the base's train+val runs are also model
          ddtf-gl-pd-tv (BCI-IV-2a) / ddtf-gl-pdx-tv (Sleep-EDF-78), item 1 alone; the others are an ablation, never a selection
  shared  BCI-IV-2a only: the shared set trained on the training and validation subjects (model ddtf-gl-shared-tv), item 1 alone
Inner and final runs go into one pool (the finals do not depend on the choice). No test subject of a fold is used to choose.

  python fs_improve2.py --target T --outer K [--round 2|3|4] [--workers 3] [--threads 6]
Writes $FS_RESULTS/improve<round>/<target>__fold<K>.json. Re-running skips every run that exists.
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
from fs_improve import FILES, copy_run, pd_config
from fs_nested import kfold_seeds
from fs_perds import TIE

MODEL = 'ddtf-gl-pdx2'
INNER_K = 3
CANDS = {   # (name, added blocks, gen, sub-windows)
    'BCIC-IV-2a': [('base', [], [], 0), ('mib', ['mib'], [], 0), ('mip', ['mip'], [], 0), ('mib+mip', ['mib', 'mip'], [], 0)],
    'SleepEDF': [('base', [], ['ctx2'], 0), ('slb', ['slb'], ['ctx2'], 0), ('slp', ['slp'], ['ctx2'], 0),
                 ('slb+slp', ['slb', 'slp'], ['ctx2'], 0), ('stk10', [], ['ctx2', 'stk10'], 0),
                 ('slb+slp+stk10', ['slb', 'slp'], ['ctx2', 'stk10'], 0)],
}
ROUND3 = {'BCIC-IV-2a': [('base', [], [], 0), ('tcsp', [], ['tcsp'], 0), ('crop5', [], [], 5)]}
ROUND4 = {'BCIC-IV-2a': [('base', [], [], 0), ('xdn', [], ['xdn'], 0), ('mirror', [], [], 0, {'mirror': True}),
                         ('xdn+mirror', [], ['xdn'], 0, {'mirror': True}), ('lda', [], [], 0, {'clf': 'lda'})]}
BASE_INNER = {'BCIC-IV-2a': 'base', 'SleepEDF': 'ctx2'}          # fs_improve.py's candidate with the same configuration
BASE_MODEL = {'BCIC-IV-2a': 'ddtf-gl-pd-tv', 'SleepEDF': 'ddtf-gl-pdx-tv'}
BASE_FINAL = {'BCIC-IV-2a': None, 'SleepEDF': 'ctx2'}        # the base's train-only final: the per-dataset set's K-fold run (BCI-IV-2a),
                                                              # fs_improve.py's ctx2 final (Sleep-EDF-78), same configuration and seed
HERE = os.path.dirname(os.path.abspath(__file__))


class Improve2:
    def __init__(self, a):
        self.a, self.t = a, ALL_TARGETS[a.target]
        self.feat, self.chain = pd_config(a.target)
        self.cands = {2: CANDS, 3: ROUND3, 4: ROUND4}[a.round][a.target]
        self.model = MODEL if a.round == 2 else f'ddtf-gl-pdx{a.round}'
        self.root = os.path.join(RUNS, a.target, f'improve{a.round}', f'fold{a.outer:03d}')
        self.pool = ThreadPoolExecutor(a.workers)
        self.seeds = kfold_seeds(a.target)
        self.out_path = os.path.join(RESULTS, f'improve{a.round}', f'{a.target}__fold{a.outer:03d}.json')
        os.makedirs(os.path.dirname(self.out_path), exist_ok=True)
        self.out = dict(target=a.target, outer_fold=a.outer, round=a.round, inner_k=INNER_K, metric=self.t['select'], tie=TIE, base_blocks=self.feat,
                        chain=self.chain, candidates=[dict(name=c[0], add_blocks=c[1], gen=c[2], crops=c[3], **(c[4] if len(c) > 4 else {})) for c in self.cands], final_trainval=True,
                        started=time.strftime('%Y-%m-%dT%H:%M:%S'))

    def log(self, msg):
        print(f'[{time.strftime("%H:%M:%S")}] {self.a.target} fold {self.a.outer}: {msg}', flush=True)

    def dump(self):
        json.dump(self.out, open(self.out_path + '.tmp', 'w'), indent=1)
        os.replace(self.out_path + '.tmp', self.out_path)

    def launch(self, cand, protocol, out, seed, trainval):
        _, blocks, gens, crops = cand[:4]
        opt = cand[4] if len(cand) > 4 else {}
        chain = self.chain + (f";clf={opt['clf']}" if opt.get('clf') else '')
        return self.pool.submit(run, self.a.target, canon('+'.join([self.feat] + blocks)), chain, 'none', self.a.outer, seed,
                                self.a.threads, True, protocol, out, None, ','.join(gens) or None, None, trainval, crops,
                                bool(opt.get('mirror')))

    def submit(self):
        futs = []
        for c in self.cands:                                   # inner runs first: they decide the choice
            for j in range(INNER_K):
                out = os.path.join(self.root, f'{c[0]}__inner{j}__s0')
                src = os.path.join(RUNS, self.a.target, 'improve', f'fold{self.a.outer:03d}', f'{BASE_INNER[self.a.target]}__inner{j}__s0')
                if c[0] == 'base' and not os.path.exists(os.path.join(out, 'metrics.json')) and os.path.exists(os.path.join(src, 'metrics.json')):
                    copy_run(src, out, f'fs_improve.py\'s inner run with the same blocks, chain, context and seed: {src}')
                    continue
                futs.append(self.launch(c, f'nested:{INNER_K}:{j}', out, 0, False))
        for c in self.cands:
            for s in self.seeds:
                futs.append(self.launch(c, 'kfold', os.path.join(self.root, f'{c[0]}__tv__s{s}'), s, True))
                out = os.path.join(self.root, f'{c[0]}__s{s}')
                b = BASE_FINAL[self.a.target]
                src = (cv_dir(self.a.target, 'ddtf-gl-pd', self.a.outer, s) if b is None else
                       os.path.join(RUNS, self.a.target, 'improve', f'fold{self.a.outer:03d}', f'{b}__s{s}'))
                if c[0] == 'base' and not os.path.exists(os.path.join(out, 'metrics.json')) and os.path.exists(os.path.join(src, 'metrics.json')):
                    copy_run(src, out, f'the same configuration and seed, trained on the training subjects: {src}')
                    continue
                futs.append(self.launch(c, 'kfold', out, s, False))
        if self.a.target == 'BCIC-IV-2a' and self.a.round == 2:
            fin = json.load(open(os.path.join(HERE, '../results/finals.json')))['univ_greedy3']
            for s in self.seeds:
                futs.append(self.pool.submit(run, self.a.target, canon(fin['feat']), fin['chain'], 'none', self.a.outer, s, self.a.threads,
                                             True, 'kfold', cv_dir(self.a.target, 'ddtf-gl-shared-tv', self.a.outer, s), None, None, None,
                                             True))
        for fu in futs:
            fu.result()

    def select(self):
        res = {}
        for name in [c[0] for c in self.cands]:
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
        order = [c[0] for c in self.cands]
        sel = min((n for n, v in ok.items() if v[0] >= top - TIE), key=lambda n: (ok[n][1], order.index(n)))
        self.out.update(inner={n: dict(score=v[0], logloss=v[1]) for n, v in res.items()}, selected=sel)
        self.log('inner: ' + ', '.join(f'{n} {v[0]:.4f}' for n, v in ok.items()) + f' -> {sel}')
        return sel

    def finish(self, sel):
        fin = {}
        for tag in ('', '__tv'):
            for c in self.cands:
                fin[c[0] + tag] = {}
                for s in self.seeds:
                    f = os.path.join(self.root, f'{c[0]}{tag}__s{s}', 'metrics.json')
                    if os.path.exists(f):
                        m = json.load(open(f))
                        fin[c[0] + tag][s] = {k: m['test'].get(k) for k in ('balanced_acc', 'kappa', 'accuracy', 'roc_auc') if k in m['test']}
        for s in self.seeds:
            for name, model, why in ((sel, self.model, 'chosen by inner CV on the fold\'s non-test subjects, trained on the training '
                                      'subjects'),
                                     (sel + '__tv', self.model + '-tv', 'chosen by inner CV on the fold\'s non-test subjects, trained on '
                                      'the training and validation subjects'),
                                     ('base__tv', BASE_MODEL[self.a.target] if self.a.round == 2 else None,
                                      'the base trained on the training and validation subjects')):
                if model is None:
                    continue
                src = os.path.join(self.root, f'{name}__s{s}')
                if os.path.exists(os.path.join(src, 'metrics.json')):
                    copy_run(src, cv_dir(self.a.target, model, self.a.outer, s), f'candidate {name}, {why}: {src}')
        self.out.update(final=fin, finished=time.strftime('%Y-%m-%dT%H:%M:%S'))
        self.dump()
        self.log(f'done; {self.model} = {sel}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', required=True, choices=list(CANDS))
    ap.add_argument('--round', type=int, default=2, choices=[2, 3, 4])
    ap.add_argument('--outer', type=int, required=True)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--threads', type=int, default=6)
    a = ap.parse_args()
    s = Improve2(a)
    s.dump()
    s.submit()
    s.finish(s.select())


if __name__ == '__main__':
    main()
