"""Cost-aware choice inside each K-fold fold (added 2026-12-06; revised the same day): from the nested search's own record of a fold
(fs_nested.py), every configuration it scored on the inner folds (the block sets of the greedy path with the fixed chain, and the
chain-stage candidates of its strict, loose and all-blocks selections) and its FLOPs per sample (fs_flops.py: the feature types it uses,
the classifier on the inner runs' feature counts). The reference is the nested search's own choice, its strict selection
(ddtf-gl-nested); the cost-aware choice is the configuration with the fewest FLOPs among those no more expensive than the reference whose
inner score is at most a tolerance below the reference's, so it never costs more than the nested search's choice and never trades more
than the tolerance of inner score for it. Two tolerances, each its own model:
  0.002  ddtf-gl-nested-cheap        a little inner score may be traded for FLOPs
  0      ddtf-gl-nested-cheap-tight  never below the reference's inner score
(The first version measured the tolerance from the best inner score of any configuration, often an expensive all-blocks one, and could
choose a more expensive configuration than the nested search's; it was withdrawn.)
No test subject is used to choose: the inner scores come from the fold's training and validation subjects only. The chosen
configuration is trained on the outer fold's training subjects with every model's K-fold seeds (a configuration identical to one of the
nested search's selections copies its final runs).

  python fs_cheap.py --target T --outer K [--workers 5] [--threads 4]
Needs the fold's record ($FS_RESULTS/nested/<target>__fold<K>.json, finished, with no missing inner score) and its inner runs. Writes
$FS_RESULTS/nested_cheap/<target>__fold<K>.json and the final runs $FS_RUNS/<target>/cv/<target>__kfold__fold<K>__<model>__s<seed>/.
"""
import argparse
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

from fs_common import ALL_TARGETS, CHAIN0, RESULTS, canon, run
from fs_cv import cv_dir
from fs_flops import PIPE, classifier, features
from fs_nested import MODELS as NESTED, inner_dir, kfold_seeds

TOLS = {'ddtf-gl-nested-cheap': 0.002, 'ddtf-gl-nested-cheap-tight': 0.0}
FILES = ('metrics.json', 'test_preds.npz', 'log.txt')


def candidates(rec):
    """{(blocks, chain): inner score} of every configuration the nested search scored in this fold."""
    out = {}
    for st in rec.get('trace', []):
        for f, v in st.get('candidates', {}).items():
            out[(canon(f), CHAIN0)] = v
    for sel in rec.get('selections', {}).values():
        for stg in sel.get('chain_stages', []):
            for ch, v in stg['candidates'].items():
                out[(canon(sel['blocks']), ch)] = v
    return out


def mflops(target, k, inner_k, feat, chain):
    """Features (the blocks used) + the classifier on the inner runs' feature counts (mean over the inner folds), MFLOPs."""
    f = sum(features(PIPE[target], feat.split('+'), []).values())
    cl = []
    for j in range(inner_k):
        m = os.path.join(inner_dir(target, k, feat, chain, j), 'metrics.json')
        if os.path.exists(m):
            cl.append(classifier(json.load(open(m)))[0])
    return (f + sum(cl) / len(cl)) / 1e6 if cl else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', required=True, choices=list(ALL_TARGETS))
    ap.add_argument('--outer', type=int, required=True)
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args()
    rp = os.path.join(RESULTS, 'nested', f'{a.target}__fold{a.outer:03d}.json')
    rec = json.load(open(rp))
    cand = candidates(rec)
    missing = [c for c, v in cand.items() if v is None]
    assert rec.get('finished') and not missing, f'{rp}: not finished or {len(missing)} inner scores missing; rerun fs_nested.py first'
    inner_k = rec['inner_k']
    cost = {c: mflops(a.target, a.outer, inner_k, *c) for c in cand}
    st = rec['selections']['strict']
    ref = (canon(st['blocks']), st['chain'])
    assert ref in cand and cost[ref] is not None, (rp, 'the strict selection is not among the scored configurations')
    out = dict(target=a.target, outer_fold=a.outer, metric=rec['metric'], n_candidates=len(cand),
               reference=dict(model=NESTED['strict'], blocks=ref[0], chain=ref[1], score=cand[ref], mflops=cost[ref]),
               candidates=[dict(blocks=f, chain=c, score=v, mflops=cost[(f, c)]) for (f, c), v in sorted(cand.items(), key=lambda kv: -kv[1])],
               started=time.strftime('%Y-%m-%dT%H:%M:%S'))
    sel_of = {(canon(s['blocks']), s.get('chain')): NESTED[lab] for lab, s in rec['selections'].items() if s.get('chain')}
    seeds = kfold_seeds(a.target)
    pool = ThreadPoolExecutor(a.workers)
    futs = []
    for model, tol in TOLS.items():
        tied = [c for c in cand if cost[c] is not None and cost[c] <= cost[ref] and cand[c] >= cand[ref] - tol - 1e-12]
        ch = min(tied, key=lambda c: (cost[c], -cand[c], c != ref))
        twin = sel_of.get(ch)
        out[model] = dict(tolerance=tol, blocks=ch[0], chain=ch[1], score=cand[ch], mflops=cost[ch], n_tied=len(tied), same_as=twin)
        for s in seeds:
            dst = cv_dir(a.target, model, a.outer, s)
            if os.path.exists(os.path.join(dst, 'metrics.json')):
                continue
            src = cv_dir(a.target, twin, a.outer, s) if twin else None
            if src and os.path.exists(os.path.join(src, 'metrics.json')):
                os.makedirs(dst, exist_ok=True)
                for f in FILES:
                    if os.path.exists(os.path.join(src, f)):
                        shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
                open(os.path.join(dst, 'source.txt'), 'w').write(f'same blocks and chain as {twin}: {src}\n')
            else:
                futs.append(pool.submit(run, a.target, ch[0], ch[1], 'none', a.outer, s, a.threads, True, 'kfold', dst))
        print(f'{a.target} fold {a.outer} {model}: {ch[0]} | {ch[1]} inner {cand[ch]:.4f} (nested {cand[ref]:.4f}), '
              f'{cost[ch]:.2f} MFLOPs (nested {cost[ref]:.2f}), {len(tied)} eligible' + (f', = {twin}' if twin else ''), flush=True)
    for fu in futs:
        fu.result()
    for model in TOLS:
        out[model]['final_seeds'] = [s for s in seeds if os.path.exists(os.path.join(cv_dir(a.target, model, a.outer, s), 'metrics.json'))]
    out['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    op = os.path.join(RESULTS, 'nested_cheap', f'{a.target}__fold{a.outer:03d}.json')
    os.makedirs(os.path.dirname(op), exist_ok=True)
    json.dump(out, open(op + '.tmp', 'w'), indent=1)
    os.replace(op + '.tmp', op)


if __name__ == '__main__':
    main()
