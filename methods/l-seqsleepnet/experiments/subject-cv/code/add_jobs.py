"""L-SeqSleepNet (released code, TensorFlow 1.15) on the pinned subject folds of tools/folds: Sleep-EDF-78 (10-fold and LOSO) and
STEW (LOSO, off-label; its K-fold runs are ../../stew-offlabel). Only the file lists change: the .mat inputs are the ones the earlier
experiments made (../../sleepedf78-cbramod-split/code/prepare_split_data.py, ../../stew-offlabel/code/{prepare_stew,convert}.py), the flags
are theirs, and each run trains, selects on its fold's validation subjects (best validation accuracy, as released) and tests once.

  Sleep-EDF   ../../sleepedf78-cbramod-split's flags: 44,000 steps (--max_eval_steps 110 at --mod_evaluate_every=400), 200-epoch
              sequences, --mod_eval_factor=10; one model per fold
  STEW        ../../stew-offlabel's flags: 5-epoch sequences (one per recording), the released 440 passes over the training data at 110
              validations (--mod_evaluate_every from the fold's training windows); one run per fold
Two runs share a GPU (--gpu_usage 0.45 each), as released. The released code sets no seed.

usage: python add_jobs.py sleepedf kfold|loso [folds ...]   |   python add_jobs.py stew rest-task|rating3 [folds ...]
Paths: LSEQ_DATA78 (~/repro-sleepmodels/data/lseq_sc78), LSEQ_STEW (~/repro-seed/lseq/STEW), FOLD_WORK (~/repro-folds: lists/, runs/,
queue/), LSEQ_SRC, TF_PY, NVML_FIX as in the earlier experiments.
"""
import json
import os
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, '../../../../..'))
E = lambda k, d: os.path.expanduser(os.environ.get(k, d))  # noqa: E731
D78, DST = E('LSEQ_DATA78', '~/repro-sleepmodels/data/lseq_sc78'), E('LSEQ_STEW', '~/repro-seed/lseq/STEW')
WORK = E('FOLD_WORK', '~/repro-folds')
SRC, PY = E('LSEQ_SRC', '~/repro-sleepmodels/lseqsleepnet-upstream'), E('TF_PY', '~/miniforge3/envs/tf115/bin/python')
NVML = E('NVML_FIX', '~/repro-braindecode/nvml-580.173.02/lib')
Q = os.path.join(E('FOLD_QUEUE', os.path.join(WORK, 'queue')), 'pending')
RUN = shlex.quote(os.path.join(REPO, 'methods/l-seqsleepnet/experiments/sleepedf20-loso/code/run_released.py')) + ' {} --mod_eval_factor=10'
q = shlex.quote
FLAGS = {'sleepedf': '--dropout_rnn 0.9 --sub_seq_len 10 --nfilter 32 --nhidden1 64 --nhidden2 64 --attention_size 64 --nsubseq 20 '
                     '--dualrnn_blocks 1 --gpu_usage 0.45',
         'stew': '--dropout_rnn 0.9 --sub_seq_len 5 --nfilter 32 --nhidden1 64 --nhidden2 64 --attention_size 64 --nsubseq 1 '
                 '--dualrnn_blocks 1 --gpu_usage 0.45'}


def sleep_lists(proto, k):
    f = json.load(open(os.path.join(REPO, 'tools/folds/SleepEDF.json')))[proto][k]
    nights = [l for p in ('train', 'eval', 'test') for l in open(os.path.join(D78, f'{p}_list.txt')) if l.strip()]
    part = {int(s): p for p, ss in (('train', f['train']), ('eval', f['val']), ('test', f['test'])) for s in ss}
    out = os.path.join(WORK, 'lists', 'SleepEDF', f'{proto}{k:03d}')
    os.makedirs(out, exist_ok=True)
    L = {'train': [], 'eval': [], 'test': []}
    for l in nights:
        rec = os.path.basename(l.split('\t')[0])[:6]                   # SC4ssN
        L[part[int(rec[3:5])]].append(l.rstrip('\n'))
    for p, v in L.items():
        open(os.path.join(out, f'{p}_list.txt'), 'w').write('\n'.join(v) + '\n')
    assert sum(map(len, L.values())) == 153
    return {p: f'--eeg_{p}_data {q(os.path.join(out, f"{p}_list.txt"))}' for p in L}, None


def stew_lists(task, k):
    f = json.load(open(os.path.join(REPO, 'tools/folds/STEW.json')))['loso'][task][k]
    idx = json.load(open(os.path.join(DST, 'index.json')))
    part = {s: p for p, ss in (('train', f['train']), ('eval', f['val']), ('test', f['test'])) for s in ss}
    out = os.path.join(WORK, 'lists', f'STEW-{task}', f'loso{k:03d}')
    os.makedirs(out, exist_ok=True)
    args, n_train = {}, 0
    for p in ('train', 'eval', 'test'):
        for s in ('eeg', 'eog', 'emg'):
            v = [f"{os.path.join(DST, 'mat', f'{task}_{tag}_{s}.mat')}\t5" for tag, m in idx['files'].items()
                 if m['subject'] in part and part[m['subject']] == p and (task == 'rest-task' or m['rating'])]
            open(os.path.join(out, f'{p}_{s}.txt'), 'w').write('\n'.join(v) + '\n')
            if p == 'train' and s == 'eeg':
                n_train = 5 * len(v)
        args[p] = ' '.join(f'--{s}_{p}_data {q(os.path.join(out, f"{p}_{s}.txt"))}' for s in ('eeg', 'eog', 'emg'))
    return args, max(1, round(440 * n_train / (8 * 5) / 110))


def main():
    kind, which = sys.argv[1], sys.argv[2]
    if kind == 'sleepedf':
        n = len(json.load(open(os.path.join(REPO, 'tools/folds/SleepEDF.json')))[which])
        ds, proto, tier = 'SleepEDF', which, 3 if which == 'kfold' else 5
    else:
        n = len(json.load(open(os.path.join(REPO, 'tools/folds/STEW.json')))['loso'][which])
        ds, proto, tier = {'rest-task': 'STEW-rest', 'rating3': 'STEW-rating3'}[which], 'loso', 2
    folds = [int(x) for x in sys.argv[3:]] or list(range(n))
    os.makedirs(Q, exist_ok=True)
    for i in range(0, len(folds), 2):
        pair = folds[i:i + 2]
        lines = ['#!/bin/bash', f'# job: L-SeqSleepNet {ds} {proto} folds {pair}', f'cd {q(SRC)}/sleepedf-20/network/lseqsleepnet',
                 f'export LD_LIBRARY_PATH={q(NVML)}${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}} TF_CPP_MIN_LOG_LEVEL=2 CUDA_VISIBLE_DEVICES=$1']
        for k in pair:
            args, every = sleep_lists(proto, k) if kind == 'sleepedf' else stew_lists(which, k)
            every = every or 400
            out = os.path.join(WORK, 'runs', f'{ds}__{proto}__fold{k:03d}__lseqsleepnet__s0') + '/'
            lines.append(f'( mkdir -p {q(out)} && echo "$(hostname) gpu $1" > {q(out)}host.txt && '
                         f'{q(PY)} -u {RUN.format("train_lseqsleepnet.py")} --mod_evaluate_every={every} {args["train"]} {args["eval"]} '
                         f'--out_dir {q(out)} {FLAGS[kind]} --max_eval_steps 110 > {q(out)}train.txt 2>&1 && '
                         f'{q(PY)} -u {RUN.format("test_lseqsleepnet.py")} {args["train"]} {args["test"]} --out_dir {q(out)} {FLAGS[kind]} '
                         f'> {q(out)}test.txt 2>&1 && rm -rf {q(out)}checkpoint* {q(out)}*.ckpt* ) &')
        lines += ['wait', ' && '.join(f'test -s {q(os.path.join(WORK, "runs", f"{ds}__{proto}__fold{k:03d}__lseqsleepnet__s0", "test_ret.mat"))}'
                                     for k in pair)]
        name = f'{tier}25_LSEQ_{ds}__{proto}__folds{"-".join(f"{k:03d}" for k in pair)}.sh'
        open(os.path.join(Q, name), 'w').write('\n'.join(lines) + '\n')
    print('queued', ds, proto, len(folds), 'folds')


if __name__ == '__main__':
    main()
