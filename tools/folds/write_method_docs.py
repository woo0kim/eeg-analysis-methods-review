"""README.md, results/results.json and results/summary.csv of every methods/<method>/experiments/subject-cv, from collect.py's output.

usage: python write_method_docs.py <collect out dir>     (tools/folds/results)
The findings paragraph of each method is written here (FINDING); every number in the tables comes from the collect output.
"""
import collections
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from summary_tables import DATASETS, MLABEL, SHORT, Tables, fmt_p, head, p_value, partial, ranked  # noqa: E402

M = os.path.normpath(os.path.join(HERE, '../../methods'))
METHOD = {'eegnet': ['eegnet'], 'eeg-conformer': ['conformer'], 'atcnet': ['bd-atcnet'], 'deepsleepnet': ['bd-deepsleepnet'],
          'dgcnn': ['dgcnn'], 'labram': ['labram'], 'cbramod': ['cbramod'], 'l-seqsleepnet': ['lseqsleepnet'],
          'ddtf-gl': ['ddtf-gl', 'ddtf-gl-plus']}
TITLE = {'eegnet': 'EEGNet', 'eeg-conformer': 'EEG Conformer', 'atcnet': 'ATCNet', 'deepsleepnet': 'DeepSleepNet', 'dgcnn': 'DGCNN',
         'labram': 'LaBraM-Base', 'cbramod': 'CBraMod', 'l-seqsleepnet': 'L-SeqSleepNet', 'ddtf-gl': 'dDTF-GL and dDTF-GL+'}
IMPL = {
    'eegnet': 'our PyTorch EEGNet-8,2, the model of [pytorch-cbramod-splits](../pytorch-cbramod-splits) (CBraMod pipeline) and of the SEED, '
              'Sleep-EDF and STEW pipeline experiments',
    'eeg-conformer': "the released model (conformer.py's blocks) as in [cbramod-splits](../cbramod-splits) and the SEED, Sleep-EDF and STEW "
                     'pipeline experiments',
    'atcnet': "braindecode 1.8.1's `ATCNet`, the implementation of every shared pipeline (the released code is TensorFlow); SEED / SEED-V "
              'scored with an evaluation batch of 512, as its earlier SEED runs',
    'deepsleepnet': "braindecode 1.8.1's `DeepSleepNet` (single-epoch), off-label outside Sleep-EDF, as in the earlier pipeline experiments",
    'dgcnn': "our port of the authors' DGCNN on 5-band differential entropy, as in [cbramod-splits](../cbramod-splits) and the pipeline experiments",
    'labram': "LaBraM-Base, released code (`run_class_finetuning.py`, unmodified, through `run_labram.py`) and weights, the recipe of "
              '[finetune-cbramod-splits](../finetune-cbramod-splits); the epoch is chosen afterwards from its saved predictions, as CBraMod\'s '
              'monitor does (best validation κ, or AUROC on binary tasks)',
    'cbramod': "CBraMod, released code (`finetune_main.py` on its four datasets; the SEED, Sleep-EDF and STEW pipelines' CBraMod) and "
               'released weights, the defaults of the earlier experiments (50 epochs, AdamW, multi_lr)',
    'l-seqsleepnet': "the released TensorFlow 1.15 code with the flags of [sleepedf78-cbramod-split](../sleepedf78-cbramod-split) "
                     '(Sleep-EDF) and [stew-offlabel](../stew-offlabel) (STEW, off-label); only the file lists change',
    'ddtf-gl': 'our implementation of the paper\'s chain (dDTF-GL) and its configuration tuned on the fixed splits\' validation subjects '
               '(dDTF-GL+, [feature-tuning](../feature-tuning)), on the cached feature files; `code/protocols.py` protocols `loso` / `kfold`',
}
FINDING = {
    'eegnet': "Under subject K-fold EEGNet is third on BCI-IV-2a (level with the best, EEG Conformer, p = 0.16) and third on SEED-V (near "
              "chance), and last on both STEW tasks and next to last on Sleep-EDF-78. Its first place on BCI-IV-2a under CBraMod's fixed "
              "5 / 2 / 2 split belonged to that split's two test subjects: over three folds EEG Conformer, ATCNet and EEGNet are level.",
    'eeg-conformer': 'Under subject K-fold EEG Conformer is first on BCI-IV-2a (0.550; ATCNet and EEGNet level, p ≥ 0.16), and in the '
                     'lower half everywhere else: last on Mumtaz2016, sixth to eighth on PhysioNet-MI, MentalArithmetic, Sleep-EDF-78, '
                     'SEED and both STEW tasks.',
    'atcnet': 'Under subject K-fold ATCNet is second on BCI-IV-2a, PhysioNet-MI and MentalArithmetic (level with the best on the first and '
              'last, p ≥ 0.43; below CBraMod on PhysioNet-MI, p = 0.002), fourth on Sleep-EDF-78 (κ 0.741, level with the first, p = '
              '0.28), sixth on Mumtaz2016, sixth to seventh on STEW and last on SEED.',
    'deepsleepnet': 'Under subject K-fold braindecode\'s DeepSleepNet is second on Sleep-EDF-78, its own task (κ 0.747, level with '
                    'L-SeqSleepNet\'s 0.750, p = 0.38). Off-label it is fourth on both motor-imagery datasets and in the lower half on the others.',
    'dgcnn': 'Under subject K-fold DGCNN loses the lead it had on Mumtaz2016 under CBraMod\'s fixed split (0.962 there): 0.855, third, '
             'level with dDTF-GL (p = 0.64); every model drops there, so that split\'s 11 test subjects were easy. It is fourth on '
             'MentalArithmetic, SEED and both STEW tasks, sixth of ten on Sleep-EDF-78 and seventh on both motor-imagery datasets.',
    'labram': 'Under subject K-fold LaBraM-Base is the steadiest model: first on MentalArithmetic and STEW\'s 3 levels, second on '
              'SEED and STEW rest vs. task, third on PhysioNet-MI and Sleep-EDF-78 (each level with the best except PhysioNet-MI); '
              'fifth on BCI-IV-2a and seventh on Mumtaz2016.',
    'cbramod': 'Under subject K-fold CBraMod is first on PhysioNet-MI (0.613, above ATCNet, p = 0.002), second on STEW\'s 3 levels, '
               'third on SEED and STEW rest vs. task and fifth on Sleep-EDF-78 (level with the first, p = 0.08); last on '
               'MentalArithmetic and on SEED-V (near chance).',
    'l-seqsleepnet': 'Under subject K-fold L-SeqSleepNet is first on Sleep-EDF-78 (κ 0.750), level with braindecode\'s DeepSleepNet, '
                     'LaBraM-Base, ATCNet and CBraMod (p ≥ 0.08); its Sleep-EDF-78 LOSO runs are queued on mcl-server. Off-label on STEW (30-s windows, not ranked with the 4-s models) LOSO gives 0.804 rest vs. task and 0.540 on 3 '
                     'levels, against 0.767 and 0.541 under its 7 folds.',
    'ddtf-gl': 'Under subject K-fold dDTF-GL+ is first on STEW rest vs. task (0.819, level with LaBraM-Base, p = 0.86), SEED (0.541, level '
               'with LaBraM-Base, p = 0.52) and SEED-V (0.287, every model near chance); second on Mumtaz2016 and third on '
               'MentalArithmetic and STEW\'s 3 levels, level with the best on each (p ≥ 0.36); seventh of ten on Sleep-EDF-78; eighth on both '
               'motor-imagery datasets. dDTF-GL itself is first on Mumtaz2016 (0.871) and last on motor imagery and Sleep-EDF-78. '
               'Neither score depends much on the protocol (K-fold, LOSO and the fixed splits within ±0.05, except Mumtaz2016, where '
               'every model is lower across folds than on the fixed split).',
}


def hosts(runs, models):
    h = collections.defaultdict(collections.Counter)
    for r in runs:
        if r['model'] in models:
            h[(r['dataset'], r['protocol'])][r.get('host', '?')] += 1
    return h


def main():
    col = sys.argv[1]
    t = Tables(col)
    runs = json.load(open(os.path.join(col, 'runs.json')))
    results = json.load(open(os.path.join(col, 'results.json')))
    for method, models in METHOD.items():
        exp = os.path.join(M, method, 'experiments', 'subject-cv')
        os.makedirs(os.path.join(exp, 'results'), exist_ok=True)
        mine = [r for r in results if r['model'] in models]
        json.dump(mine, open(os.path.join(exp, 'results', 'results.json'), 'w'), indent=1)
        lines = [f'# {TITLE[method]}: subject K-fold and leave one subject out', '',
                 '**Question.** How does the model rank when every model is trained, selected and tested on the same subject folds, '
                 'cross-validated over all subjects, instead of on one fixed subject split? Subject K-fold is the repository\'s protocol '
                 'since 2026-11-29; leave one subject out (LOSO) runs alongside. Folds, rules and tools: [tools/folds](../../../../tools/folds).', '',
                 f'**Answer.** {FINDING[method]}', '',
                 '## Results', '',
                 'Score pooled over the folds of a seed (every sample predicted once by a model that never saw its subject), mean ± SD '
                 'over seeds (K-fold: seeds 0–2, Sleep-EDF-78 seed 0, STEW seeds 0–4; LOSO: seed 0); rank among the models run on the '
                 'same folds (1 = best of n); Wilcoxon p against the best model of the dataset over the (seed, fold) runs. The fixed-split '
                 'score is the earlier experiment\'s (mean over seeds 0–4; Sleep-EDF-78 on its common test set). ᵃ fewer seeds than the '
                 'protocol\'s (still running).', '']
        for m in models:
            if len(models) > 1:
                lines += [f'**{MLABEL[m]}**', '']
            lines += ['| Dataset | Metric | K-fold: score ± SD (rank / n) | vs. best | LOSO (rank / n) | Fixed split, earlier |', '|---|---|---|---|---|---|']
            for ds in DATASETS:
                if (ds, 'kfold', m) not in t.res and (ds, 'loso', m) not in t.res:
                    continue
                rows = ranked(ds, 'kfold', t.res)
                r = t.res.get((ds, 'kfold', m))
                p = '–'
                if rows and r and r.get('pooled') and r is not rows[0]:
                    p = fmt_p(p_value(ds, 'kfold', rows[0], r, t.per_run))
                elif rows and r is rows[0]:
                    p = 'best'
                if r and r.get('pooled'):
                    v = r['pooled'][head(ds)]
                    k = f'{v[0]:.4f}' + (f' ± {v[1]:.4f}' if v[1] is not None else '')
                    if (ds, 'kfold', m) in t.rank:
                        k += ' ({} / {})'.format(*t.rank[(ds, 'kfold', m)])
                    if partial(r, ds, 'kfold'):
                        k += ' ᵃ'
                else:
                    k = t.score(ds, 'kfold', m)
                lines.append(f'| {SHORT[ds]} | {head(ds).replace("_", " ")} | {k} | {p} | {t.score(ds, "loso", m)} | {t.fixed_score(ds, m)} |')
            lines.append('')
        hs = hosts(runs, models)
        by_host = collections.defaultdict(list)
        for (d, p), c in sorted(hs.items(), key=lambda kv: (DATASETS.index(kv[0][0]), kv[0][1])):
            for h in c:
                if h != '?':
                    by_host[h].append(f'{SHORT[d]} {"K-fold" if p == "kfold" else "LOSO"}')
        hw = '; '.join(f'{h}: ' + ', '.join(v) for h, v in sorted(by_host.items()))
        if any('?' in c for (d, p), c in hs.items()):
            hw += '; STEW K-fold: as recorded in the earlier STEW experiments'
        lines += ['## Setup', '',
                  f'- **Model and recipe:** {IMPL[method]}. Each dataset\'s shared pipeline runs unchanged (samples, preprocessing, '
                  'optimizer, epochs, checkpoint rule, metric code); only the subjects of training, validation and test change.',
                  '- **Folds** (`tools/folds/<dataset>.json`): LOSO tests one subject and validates on 20% of the others; K-fold deals '
                  'the subjects into K folds (5; BCI-IV-2a 3, Sleep-EDF-78 10; STEW its existing 7, so STEW\'s K-fold runs are the ones '
                  'of the earlier STEW experiments) and validates on 20% of the non-test subjects. Mumtaz2016 class-stratified, '
                  'Sleep-EDF-78 age-stratified.',
                  '- **Selection:** the networks keep the epoch with the best validation κ (AUROC on binary tasks), as on the fixed '
                  'splits; dDTF-GL has no epochs and only scores its validation part; dDTF-GL+ runs the configuration selected on the '
                  'fixed splits\' validation subjects, some of whom are test subjects in these folds (a mild advantage for it).',
                  f'- **Hardware** (`host` of each run): {hw}. mcl-server: 8× Quadro M6000 12 GB; mcl-server2: RTX A6000 48 GB, two runs '
                  'per GPU; dDTF-GL runs on CPU.', '',
                  '## Files and reproduction', '',
                  '- `logs/runs/<dataset>__<loso|kfold>__fold<NNN>__<model>__s<seed>/`: `record.json` (fold, test subjects, metrics, '
                  'selected epoch, host), `test.npz` (test labels, predictions, binary scores), and the run\'s log without progress bars '
                  '(`log.txt` / `stdout.txt`), per-epoch `metrics.json` where the pipeline writes one, `fold.json` (subjects and sample '
                  'counts).',
                  '- `results/results.json`: this model\'s rows of the collection; `results/summary.csv`: the RESULTS.md rows.', '',
                  '```bash',
                  '# recompute every number of every model (numpy, scipy, scikit-learn; no data, no GPU)',
                  'python tools/folds/link_stew_kfold.py /tmp/stewk          # STEW\'s K-fold runs live in the earlier STEW experiments',
                  'python tools/folds/collect.py --out /tmp/folds methods/*/experiments/subject-cv/logs/runs /tmp/stewk',
                  'python tools/folds/summary_tables.py /tmp/folds',
                  '# re-run (GPU servers, data under $EEG_DATA_ROOT): queue a model on a dataset\'s folds',
                  'python tools/folds/add_jobs.py <dataset> kfold <model> --tier 1 --seeds 0 1 2 && python tools/run_queue.py 0 1 2 3',
                  '```', '']
        if method == 'ddtf-gl':
            lines[-3:-3] = ['python methods/ddtf-gl/code/jobs.py subject-cv            # dDTF-GL\'s runs (CPU): code/run_jobs.sh subject-cv']
        if method == 'l-seqsleepnet':
            lines[-3:-3] = ['python methods/l-seqsleepnet/experiments/subject-cv/code/add_jobs.py sleepedf kfold   # then code/export.py']
        open(os.path.join(exp, 'README.md'), 'w').write('\n'.join(lines))
        with open(os.path.join(exp, 'results', 'summary.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['method', 'dataset', 'protocol', 'setting', 'metric', 'paper_mean', 'paper_std', 'paper_source', 'ours_mean', 'ours_std',
                        'n_runs', 'headline'])
            for r in mine:
                if not r.get('pooled'):
                    continue
                ds = r['dataset']
                dname = {'BCIC-IV-2a': 'BCI-IV-2a', 'SleepEDF': 'Sleep-EDF-78', 'STEW-rest': 'STEW', 'STEW-rating3': 'STEW'}.get(ds, ds)
                proto = ('subject K-fold' if r['protocol'] == 'kfold' else 'leave one subject out') + \
                        {'STEW-rest': ', rest vs. task', 'STEW-rating3': ', 3 rating levels'}.get(ds, '') + f' ({r["n_folds"]} folds)'
                for metric in ('balanced_acc', 'kappa', 'weighted_f1', 'accuracy', 'roc_auc'):
                    if metric not in r['pooled']:
                        continue
                    mean, sd = r['pooled'][metric]
                    w.writerow([MLABEL[r['model']], dname, proto, 'pooled over folds; tools/folds', metric, '', '', '', round(mean, 4),
                                '' if sd is None else round(sd, 4), len(r['seeds_complete']) * r['n_folds'],
                                int(metric == head(ds) and r['protocol'] == 'kfold')])
        print('wrote', exp)


if __name__ == '__main__':
    main()
