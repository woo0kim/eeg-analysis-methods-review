"""Every number of the feature search recomputed from the committed runs (../logs) and the committed dDTF-GL / dDTF-GL+ runs of the
pipeline experiments; numpy, scipy and scikit-learn only, no EEG data.

  python fs_collect.py <out dir>     -> <out>/{screen,greedy_mi,greedy_all,val_extra,baselines,report,sleepedf_common}.json,
                                        perds_<target>.json (the per-dataset search, fs_perds.py), results.txt

The validation scores (screen, both greedy searches, val_extra) come from each run's validation predictions; the greedy searches are
replayed step by step with fs_search.py's rule (pools and minimum gains as in reproduce.sh train), the per-dataset searches with
fs_perds.py's own code (every run exists, so nothing runs). The test scores (report) come from
the final runs, the dDTF-GL / dDTF-GL+ rows (baselines) from ../../<pipeline experiment>/logs/runs as fs_baselines.py scores them, and
Sleep-EDF-78's κ on the common test set (20,976 epochs, as SUMMARY.md) from ../../../../cbramod/experiments/finetune-sleepedf/results/
test_epochs.json. Each recomputed file is compared with ../results (largest absolute difference printed).
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
OUT = os.path.abspath(sys.argv[1])
os.environ['FS_RUNS'] = os.path.join(EXP, 'logs')
os.environ['FS_RESULTS'] = OUT
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
from scipy.stats import ttest_ind  # noqa: E402
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score  # noqa: E402

from fs_common import CHAIN0, NEW, OLD, TARGETS, canon, run_dir, test_scores, val_score  # noqa: E402

READ = set()                      # run directories whose predictions were read
_load = np.load


def _tracked(path, *a, **k):
    READ.add(os.path.dirname(os.path.abspath(path)))
    return _load(path, *a, **k)


np.load = _tracked

REPO = os.path.abspath(os.path.join(EXP, '../../../..'))
COMMITTED = os.path.join(EXP, 'results')
ALL = list(TARGETS)
MI = [t for t in TARGETS if TARGETS[t].get('mi')]
GREEDY = {'mi': dict(pool=None, min_gain=0.005),     # reproduce.sh train, stage 2
          'all': dict(pool='wav,wava,wavt,spec,spect,stat,statt,coh,graph,asym,rtime'.split(','), min_gain=0.01)}
MAX_STEPS = 4
PERDS_MAX_STEPS = 6                                 # fs_perds.py's --max-steps in reproduce.sh train
os.makedirs(OUT, exist_ok=True)


def save(name, obj):
    json.dump(obj, open(os.path.join(OUT, name), 'w'), indent=1)


def have(target, feat, final=False):
    t = TARGETS[target]
    return all(os.path.exists(os.path.join(run_dir(target, feat, CHAIN0, 'none', f, s, final), 'metrics.json'))
               for f in t['folds'] for s in (range(5) if final else t['seeds']))


# ---- screen: every block alone on every target that has it
screen = {'val': {}}
for k in OLD + NEW:
    for t in ALL:
        if have(t, k):
            screen['val'].setdefault(k, {})[t] = val_score(t, k, CHAIN0, 'none')
screen.update(chain=CHAIN0, metric={t: TARGETS[t]['select'] for t in ALL})
save('screen.json', screen)
sc = screen['val']
ref = {t: max(row[t] for row in sc.values() if t in row) for t in ALL}
worst = {t: min(row[t] for row in sc.values() if t in row) for t in ALL}


def objective(rep, kind, table, targets):
    if kind == 'mi':
        return float(np.mean([table[(rep, t)] for t in MI]))
    return float(np.mean([(table[(rep, t)] - TARGETS[t]['chance']) / (ref[t] - TARGETS[t]['chance']) for t in targets]))


# ---- the two greedy searches, replayed
for kind, g in GREEDY.items():
    targets = MI if kind == 'mi' else ALL
    pool = g['pool'] or list(sc)
    table = {(k, t): sc[k].get(t, worst[t]) for k in pool for t in ALL}
    cur = sorted(pool, key=lambda k: -objective(k, kind, table, targets))[0]
    best = objective(cur, kind, table, targets)
    trace = [dict(step=0, rep=cur, objective=best, candidates={k: objective(k, kind, table, targets) for k in pool})]
    for step in range(1, MAX_STEPS + 1):
        cands = [canon(f'{cur}+{k}') for k in pool if k not in cur.split('+')]
        table.update({(r, t): val_score(t, r, CHAIN0, 'none') for r in cands for t in targets})
        obj = {r: objective(r, kind, table, targets) for r in cands}
        top = max(obj, key=obj.get)
        trace.append(dict(step=step, rep=top, objective=obj[top], candidates=obj,
                          per_target={r: {t: table[(r, t)] for t in targets} for r in cands}))
        if obj[top] < best + g['min_gain']:
            break
        cur, best = top, obj[top]
    save(f'greedy_{kind}.json', dict(objective=kind, selected=cur, selected_objective=best, ref=ref, trace=trace))

# ---- validation scores of the extra representations (stage 4)
extra = {}
for r in json.load(open(os.path.join(COMMITTED, 'val_extra.json'))):
    tab = {(r, t): val_score(t, r, CHAIN0, 'none') for t in ALL}
    extra[r] = dict(per_target={t: tab[(r, t)] for t in ALL}, all=objective(r, 'all', tab, ALL), mi=objective(r, 'mi', tab, ALL))
save('val_extra.json', extra)

# ---- dDTF-GL and dDTF-GL+ from the pipeline experiments' committed runs (fs_baselines.py)
PIPE = {'BCIC-IV-2a': ('cbramod-splits', lambda v, f, s: f'BCIC-IV-2a__{v}__s{s}', [None], 'balanced_acc'),
        'PhysioNet-MI': ('cbramod-splits', lambda v, f, s: f'PhysioNet-MI__{v}__s{s}', [None], 'balanced_acc'),
        'Mumtaz2016': ('cbramod-splits', lambda v, f, s: f'Mumtaz2016__{v}__s{s}', [None], 'balanced_acc'),
        'MentalArithmetic': ('cbramod-splits', lambda v, f, s: f'MentalArithmetic__{v}__s{s}', [None], 'balanced_acc'),
        'STEW-rest': ('stew-cbramod-pipeline', lambda v, f, s: f'rest-task__fold{f}__{v}__s{s}', list(range(7)), 'accuracy'),
        'SleepEDF': ('sleepedf-cbramod-pipeline', lambda v, f, s: f'SleepEDF__{v}__s{s}', [None], 'kappa'),
        'SEED': ('seed-cbramod-pipeline', lambda v, f, s: f'SEED__subject__{v}__s{s}', [None], 'balanced_acc')}
M = {'balanced_acc': balanced_accuracy_score, 'accuracy': accuracy_score, 'kappa': cohen_kappa_score}
te = json.load(open(os.path.join(REPO, 'methods/cbramod/experiments/finetune-sleepedf/results/test_epochs.json')))
labels, mask = np.array(te['labels']), np.array(te['common_mask'], bool)


def sleep_kappa(npz):
    z = np.load(npz)
    y, p = z['y'].astype(int), z['pred'].astype(int)
    assert np.array_equal(y, labels), 'test order differs from the pipeline test epochs'
    return float(cohen_kappa_score(y, p)), float(cohen_kappa_score(y[mask], p[mask]))


base, base_common = {}, {}
for t, (exp, name, folds, metric) in PIPE.items():
    for v in ('ddtf-gl', 'ddtf-gl-plus'):
        vals = []
        for s in range(5):
            ys, ps = [], []
            for f in folds:
                z = np.load(os.path.join(REPO, 'methods/ddtf-gl/experiments', exp, 'logs/runs', name(v, f, s), 'test_preds.npz'))
                ys.append(z['y'].astype(int)), ps.append(z['pred'].astype(int))
            vals.append(float(M[metric](np.concatenate(ys), np.concatenate(ps))))
            if t == 'SleepEDF':
                base_common.setdefault(v, []).append(
                    sleep_kappa(os.path.join(REPO, 'methods/ddtf-gl/experiments', exp, 'logs/runs', name(v, None, s), 'test_preds.npz'))[1])
        base.setdefault(t, {})[v] = dict(metric=metric, per_seed=vals, mean=float(np.mean(vals)), sd=float(np.std(vals, ddof=1)))
save('baselines.json', base)

# ---- test scores of the final runs (fs_report.py), Sleep-EDF-78 on the common test set
finals = json.load(open(os.path.join(COMMITTED, 'finals.json')))
save('finals.json', finals)
rep, common = {}, {}
for lab, f in finals.items():
    rep[lab] = dict(feat=f['feat'], chain=f['chain'], norm=f['norm'], targets={})
    for t in f['targets']:
        metric = base[t]['ddtf-gl']['metric']
        v = test_scores(t, f['feat'], f['chain'], f['norm'], metric)
        row = dict(metric=metric, per_seed=v, mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)))
        for b in ('ddtf-gl', 'ddtf-gl-plus'):
            bv = base[t][b]['per_seed']
            row[f'delta_{b}'] = row['mean'] - float(np.mean(bv))
            row[f'p_{b}'] = float(ttest_ind(v, bv, equal_var=False).pvalue)
        rep[lab]['targets'][t] = row
        if t == 'SleepEDF':
            d0 = run_dir(t, f['feat'], f['chain'], f['norm'], None, 0, final=True)
            used = json.load(open(os.path.join(d0, 'metrics.json')))['feat']        # the blocks Sleep-EDF has (no asym)
            common[lab if lab.startswith('pd_') else used] = {str(s): dict(zip(('full', 'common'), sleep_kappa(
                os.path.join(run_dir(t, f['feat'], f['chain'], f['norm'], None, s, final=True), 'test_preds.npz')))) for s in range(5)}
save('report.json', rep)
save('sleepedf_common.json', common)

# ---- the per-dataset searches, replayed (fs_perds.py; writes <out>/perds_<target>.json)
import fs_perds  # noqa: E402

fs_perds.QUIET = True
perds = []
for f in sorted(glob.glob(os.path.join(COMMITTED, 'perds_*.json'))):
    c = json.load(open(f))
    fs_perds.pipeline(c['target'], lambda jobs: None, argparse.Namespace(min_gain=c['min_gain'], max_steps=PERDS_MAX_STEPS))
    perds.append(c['target'])
finals = json.load(open(os.path.join(OUT, 'finals.json')))      # unchanged by the replays (the same registrations)

# ---- every run directory accounted for
runs = {os.path.dirname(os.path.abspath(f)) for f in glob.glob(os.path.join(EXP, 'logs/*/*/*/metrics.json'))}
unread = runs - READ
print(f'{len(runs)} run directories in logs/, {len(runs & READ)} read' + (f'; not read: {sorted(unread)[:5]}' if unread else ''))


# ---- compare with the committed results
def leaves(o, path=''):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from leaves(v, f'{path}/{k}')
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from leaves(v, f'{path}[{i}]')
    else:
        yield path, o


ok = True
for name in ['screen', 'greedy_mi', 'greedy_all', 'val_extra', 'baselines', 'finals', 'report', 'sleepedf_common'] + [f'perds_{t}' for t in perds]:
    a = dict(leaves(json.load(open(os.path.join(OUT, f'{name}.json')))))
    b = dict(leaves(json.load(open(os.path.join(COMMITTED, f'{name}.json')))))
    num = [abs(a[k] - b[k]) for k in a.keys() & b.keys() if isinstance(a[k], float) and isinstance(b[k], (int, float))]
    other = [k for k in a.keys() & b.keys() if not isinstance(a[k], float) and a[k] != b[k]]
    keys = a.keys() ^ b.keys()
    ok &= not other and not keys and max(num, default=0) < 1e-9
    print(f'{name + ".json":22s} {len(a):5d} values, largest |difference| to results/ {max(num, default=0):.1e}'
          + (f'; {len(other)} other differences' if other else '') + (f'; {len(keys)} keys only on one side' if keys else ''))
print('every result reproduced' if ok else 'DIFFERENCES to results/')

# ---- results.txt
NAME = {'BCIC-IV-2a': 'BCI-IV-2a', 'PhysioNet-MI': 'PhysioNet-MI', 'Mumtaz2016': 'Mumtaz2016', 'MentalArithmetic': 'MentalArithmetic',
        'STEW-rest': 'STEW rest vs. task', 'SleepEDF': 'Sleep-EDF-78', 'SEED': 'SEED, subject split'}
LABEL = {**{f'pd_feat_{t}': 'per-dataset blocks' for t in TARGETS}, **{f'pd_full_{t}': 'per-dataset + chain' for t in TARGETS},
         'mi_wava': 'wava alone', 'mi_greedy': 'MI set', 'mi_greedy_rest': 'MI set', 'univ_wav_wava': 'shared, 2 blocks',
         'univ_greedy2': 'shared, 3 blocks', 'univ_greedy3': 'shared set'}
L = []
w = L.append
w('dDTF-GL feature search: validation scores (search seeds) and test scores (seeds 0-4), recomputed from logs/ by fs_collect.py.')
w(f'Chain of every run: {CHAIN0} (standardise, all features, LNT, XGBoost); norm none.')
w('')
w('1. Screen: validation score of every block alone (kappa; AUROC on Mumtaz2016 and MentalArithmetic). share = mean over the')
w('   targets of (score - chance) / (best single block - chance); "-": the dataset has no such block.')
w('')
w(f'{"block":7s} ' + ' '.join(f'{t[:12]:>12s}' for t in ALL) + '   share')
share = {k: np.mean([(row[t] - TARGETS[t]['chance']) / (ref[t] - TARGETS[t]['chance']) for t in ALL if t in row]) for k, row in sc.items()}
for k in sorted(sc, key=lambda k: -share[k]):
    w(f'{k:7s} ' + ' '.join(f'{sc[k][t]:12.4f}' if t in sc[k] else f'{"-":>12s}' for t in ALL) + f'   {share[k]:.3f}')
for kind, title in (('mi', 'mean kappa on BCI-IV-2a and PhysioNet-MI, minimum gain 0.005'),
                    ('all', 'mean share of the best single block over the seven targets, minimum gain 0.01')):
    g = json.load(open(os.path.join(OUT, f'greedy_{kind}.json')))
    w('')
    w(f'2{"a" if kind == "mi" else "b"}. Greedy search, objective "{kind}": {title}. Selected: {g["selected"]} ({g["selected_objective"]:.4f})')
    for s in g['trace']:
        kept = set(s['rep'].split('+')) <= set(g['selected'].split('+'))     # the representations only grow
        w(f'   step {s["step"]}: best {s["rep"]:28s} {s["objective"]:.4f}' + ('' if kept else '   (below the minimum gain: not kept)'))
w('')
w('3. Validation scores of the union and its parts (stage 4)')
for r, d in extra.items():
    w(f'   {r:24s} all {d["all"]:.4f}  mi {d["mi"]:.4f}  ' + '  '.join(f'{t} {v:.4f}' for t, v in d['per_target'].items()))
w('')
w('4. Test: mean +- SD over seeds 0-4; delta and Welch p against dDTF-GL and dDTF-GL+ (the committed runs). Metric: balanced')
w('   accuracy; accuracy pooled over the 7 test folds on STEW; kappa over all 21,080 test epochs on Sleep-EDF-78.')
for t in ALL:
    w('')
    w(f'   {NAME[t]} ({base[t]["ddtf-gl"]["metric"]})')
    w(f'     {"dDTF-GL":36s} {base[t]["ddtf-gl"]["mean"]:.4f} +- {base[t]["ddtf-gl"]["sd"]:.4f}')
    w(f'     {"dDTF-GL+":36s} {base[t]["ddtf-gl-plus"]["mean"]:.4f} +- {base[t]["ddtf-gl-plus"]["sd"]:.4f}')
    for lab in rep:
        if t in rep[lab]['targets']:
            r = rep[lab]['targets'][t]
            w(f'     {LABEL[lab] + " (" + rep[lab]["feat"] + ")":36s} {r["mean"]:.4f} +- {r["sd"]:.4f}   vs dDTF-GL {r["delta_ddtf-gl"]:+.4f}'
              f' (p {r["p_ddtf-gl"]:.1e})   vs dDTF-GL+ {r["delta_ddtf-gl-plus"]:+.4f} (p {r["p_ddtf-gl-plus"]:.1e})')
w('')
w('5. Sleep-EDF-78, kappa on the common test set (20,976 epochs, SUMMARY.md), mean +- SD over seeds 0-4')
for v, vals in base_common.items():
    w(f'   {"dDTF-GL" if v == "ddtf-gl" else "dDTF-GL+":24s} {np.mean(vals):.4f} +- {np.std(vals, ddof=1):.4f}')
for k, per in common.items():
    vals = [per[str(s)]['common'] for s in range(5)]
    w(f'   {k:24s} {np.mean(vals):.4f} +- {np.std(vals, ddof=1):.4f}')
if perds:
    w('')
    w('6. Per-dataset search (fs_perds.py): each target\'s own greedy forward selection over its blocks with the chain above (minimum')
    w('   gain 0.005 on the checkpoint metric; candidates within 0.001 tied, lowest validation log loss wins), then dDTF-GL+\'s chain')
    w('   stages on the selected blocks (tune.py: projections, counts, classifier; strictly higher validation score replaces).')
    for t in perds:
        c = json.load(open(os.path.join(OUT, f'perds_{t}.json')))
        w('')
        w(f'   {NAME[t]} ({c["metric"]}; blocks: {", ".join(c["blocks"])})')
        for s_ in c['trace']:
            if s_['rep'] is None:
                done = {r: v for r, v in s_['candidates'].items() if v is not None}
                top = max(done, key=done.get)
                w(f'     step {s_["step"]}: best {top} {done[top]:.4f}   (below the minimum gain: stop)')
            else:
                w(f'     step {s_["step"]}: {s_["rep"]} {s_["score"]:.4f}')
        for st in c.get('chain_stages', []):
            w(f'     chain, {st["stage"]:11s}: {st["selected"]}  {st["score"]:.4f}')
open(os.path.join(OUT, 'results.txt'), 'w').write('\n'.join(L) + '\n')
