"""Queue network runs on the pinned LOSO / K-fold subject folds (tools/folds/<dataset>.json) for tools/run_queue.py.

Each job is the command of the dataset's shared pipeline, exactly as its own add_jobs.py writes it (same script, environment, recipe,
checkpoint rule), with only the subjects changed:
  BCIC-IV-2a, PhysioNet-MI, Mumtaz2016, MentalArithmetic, SEED, SEED-V   the LMDB pipelines: FOLD_* variables and tools/folds/site on
            PYTHONPATH make every loader read the fold's key lists (fold_shim.py); FOLD_OUT keeps the test predictions
  SleepEDF  a dataset directory per fold whose split.json holds the fold's subjects (sleep_fold_dir.py)
  STEW-rest, STEW-rating3   finetune-stew's loaders with --folds tools/folds/STEW.json#loso
Pipelines and models (one implementation per model: the released code where there is one, else braindecode's):
  eegnet          our PyTorch EEGNet-8,2            methods/eegnet/experiments/pytorch-cbramod-splits (SEED, Sleep-EDF, STEW: the same model in
                                                    each pipeline's model file)
  conformer       EEG Conformer, released model      methods/eeg-conformer/experiments/cbramod-splits/code/run_models.py and the pipelines' files
  bd-atcnet       braindecode ATCNet
  bd-deepsleepnet braindecode DeepSleepNet (off-label outside Sleep-EDF)
  dgcnn           our port of the authors' DGCNN, DE input
  labram          LaBraM-Base, released code and weights
  cbramod         CBraMod, released code and weights

usage: python tools/folds/add_jobs.py <dataset> <loso|kfold> <model> --tier T [--seeds 0 1 2] [--folds 0 5 ...]

Paths (defaults = the mcl-server layout): EEG_DATA_ROOT (~/data), FOLD_WORK (runs/ and sleep fold dirs; ~/repro-folds), FOLD_QUEUE
($FOLD_WORK/queue), STEW_WORK (finetune-stew's windows.npz; ~/repro-seed/stew), CBRAMOD_PY (~/miniforge3/envs/cbramod/bin/python: CBraMod and
EEGNet on CBraMod's four datasets, as their original runs), BD_PY (~/miniforge3/envs/bd-labram/bin/python: every other PyTorch model),
LABRAM_PY (~/miniforge3/envs/labram/bin/python), CBRAMOD_WEIGHTS (~/CBraMod/pretrained_weights/pretrained_weights.pth), NVML_FIX.
"""
import argparse
import json
import os
import shlex

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, '../..'))
M = os.path.join(REPO, 'methods')
E = lambda k, d: os.path.expanduser(os.environ.get(k, d))  # noqa: E731
D, WORK = E('EEG_DATA_ROOT', '~/data'), E('FOLD_WORK', '~/repro-folds')
QUEUE = E('FOLD_QUEUE', os.path.join(WORK, 'queue'))
STEW_WORK = E('STEW_WORK', '~/repro-seed/stew')
CPY, BPY, LPY = (E('CBRAMOD_PY', '~/miniforge3/envs/cbramod/bin/python'), E('BD_PY', '~/miniforge3/envs/bd-labram/bin/python'),
                 E('LABRAM_PY', '~/miniforge3/envs/labram/bin/python'))
WEIGHTS = E('CBRAMOD_WEIGHTS', '~/CBraMod/pretrained_weights/pretrained_weights.pth')
NVML = E('NVML_FIX', '~/repro-braindecode/nvml-580.173.02/lib')
CSRC, LSRC = os.path.join(M, 'cbramod/upstream'), os.path.join(M, 'labram/upstream')
LMDB = {'BCIC-IV-2a': f'{D}/bciciv2a/processed_inde_avg_filter', 'PhysioNet-MI': f'{D}/physio/processed_average',
        'Mumtaz2016': f'{D}/mumtaz/processed_lmdb_75hz', 'MentalArithmetic': f'{D}/mental_arithmetic/processed',
        'SEED': f'{D}/SEED/processed_subject', 'SEED-V': f'{D}/SEED-V/processed_subject'}
CB4_CLASSES = {'BCIC-IV-2a': 4, 'PhysioNet-MI': 4, 'Mumtaz2016': 2, 'MentalArithmetic': 2}
SLEEP_ACCUM = {'conformer': 16, 'cbramod': 2, 'labram': 2, 'bd-atcnet': 1, 'eegnet': 1, 'bd-deepsleepnet': 2, 'dgcnn': 1}
MODELS = ('bd-atcnet', 'cbramod', 'labram', 'conformer', 'bd-deepsleepnet', 'eegnet', 'dgcnn')
PRIO = {m: 10 * (i + 1) for i, m in enumerate(MODELS)}           # within a tier: the slow models first
LABRAM_RECIPE = ('--model labram_base_patch200_200 --weight_decay 0.05 --batch_size 64 --lr 5e-4 --update_freq 1 --warmup_epochs 5 '
                 '--epochs 50 --layer_decay 0.65 --drop_path 0.1 --disable_rel_pos_bias --abs_pos_emb --disable_qkv_bias --no_save_ckpt')
q = shlex.quote


def labram_env():
    return ('export RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=$((20000 + $$ % 20000)) OMP_NUM_THREADS=1\n'
            f'cd {q(LSRC)}\n')


def command(ds, proto, k, model, seed, run):
    """The pipeline's command for one fold, and the lines that set up its split."""
    if ds in CB4_CLASSES or ds in ('SEED', 'SEED-V'):
        setup = (f'export PYTHONPATH={q(os.path.join(HERE, "site"))}${{PYTHONPATH:+:$PYTHONPATH}} FOLD_DATASET={ds} '
                 f'FOLD_PROTOCOL={proto} FOLD_INDEX={k} FOLD_OUT={q(run)}\n')
        data = LMDB[ds]
    if ds in CB4_CLASSES:
        if model == 'labram':
            return setup + labram_env() + (
                f'{q(LPY)} -u {q(M + "/labram/experiments/finetune-cbramod-splits/code/run_labram.py")} --dataset {ds} '
                f'--datasets_dir {q(data)} --finetune {q(LSRC + "/checkpoints/labram-base.pth")} {LABRAM_RECIPE} --seed {seed} '
                f'--output_dir {q(run)} > {q(run + "/stdout.txt")} 2>&1\n')
        if model in ('cbramod', 'eegnet'):
            prog = ('finetune_main.py' if model == 'cbramod' else q(M + '/eegnet/experiments/pytorch-cbramod-splits/code/run_eegnet.py'))
            extra = f' --num_of_classes {CB4_CLASSES[ds]} --foundation_dir {q(WEIGHTS)}' if model == 'cbramod' else ''
            return setup + f'cd {q(CSRC)}\n' + (
                f'{q(CPY)} -u {prog} --seed {seed} --cuda 0{extra} --downstream_dataset {ds} --datasets_dir {q(data)} '
                f'--model_dir {q(run + "/ckpt")} > {q(run + "/log.txt")} 2>&1\n')
        prog = (M + '/dgcnn/experiments/cbramod-splits/code/run_dgcnn.py' if model == 'dgcnn'
                else M + '/eeg-conformer/experiments/cbramod-splits/code/run_models.py')
        return setup + (f'{q(BPY)} -u {q(prog)} --downstream_dataset {ds} --datasets_dir {q(data)} --model {model} --seed {seed} '
                        f'--model_dir {q(run + "/ckpt")} > {q(run + "/log.txt")} 2>&1\n')
    if ds in ('SEED', 'SEED-V'):
        if model == 'labram':
            return setup + labram_env() + (
                f'{q(LPY)} -u {q(M + "/labram/experiments/seed-cbramod-pipeline/code/run_labram_seed.py")} '
                f'--finetune {q(LSRC + "/checkpoints/labram-base.pth")} --dataset {ds} --datasets_dir {q(data)} {LABRAM_RECIPE} '
                f'--seed {seed} --output_dir {q(run)} > {q(run + "/stdout.txt")} 2>&1\n')
        ev = 'EVAL_BATCH=512 ' if model == 'bd-atcnet' else ''      # as ATCNet's later SEED runs; predictions do not depend on it
        return setup + (f'{ev}{q(BPY)} -u {q(M + "/cbramod/experiments/finetune-seed/code/run_emo.py")} --model {model} --seed {seed} '
                        f'--datasets_dir {q(data)} --num_of_classes {3 if ds == "SEED" else 5} --model_dir {q(run)} --epochs 50 '
                        f'> {q(run + "/log.txt")} 2>&1\n')
    if ds == 'SleepEDF':
        fd = os.path.join(WORK, 'sleep_folds', f'{proto}_{k:03d}')
        return (f'python3 {q(os.path.join(HERE, "sleep_fold_dir.py"))} {proto} {k} {q(D + "/sleep_edfx/processed_seq20")} {q(fd)}\n'
                f'{q(BPY)} -u {q(M + "/cbramod/experiments/finetune-sleepedf/code/run_seq.py")} --model {model} --seed {seed} '
                f'--accum {SLEEP_ACCUM[model]} --datasets_dir {q(fd)} --model_dir {q(run)} > {q(run + "/log.txt")} 2>&1\n')
    if ds in ('STEW-rest', 'STEW-rating3'):
        task = 'rest-task' if ds == 'STEW-rest' else 'rating3'
        folds = q(os.path.join(HERE, 'STEW.json') + f'#{proto}')
        if model == 'labram':
            return labram_env() + (
                f'{q(LPY)} -u {q(M + "/labram/experiments/stew-cbramod-pipeline/code/run_labram_stew.py")} --stew_task {task} '
                f'--stew_fold {k} --stew_root {q(STEW_WORK)} --stew_folds {folds} --dataset STEW '
                f'--finetune {q(LSRC + "/checkpoints/labram-base.pth")} {LABRAM_RECIPE} --seed {seed} --output_dir {q(run)} '
                f'> {q(run + "/stdout.txt")} 2>&1\n')
        return (f'{q(BPY)} -u {q(M + "/cbramod/experiments/finetune-stew/code/run_stew.py")} --model {model} --task {task} --fold {k} '
                f'--seed {seed} --root {q(STEW_WORK)} --folds {folds} --model_dir {q(run)} --epochs 50 > {q(run + "/log.txt")} 2>&1\n')
    raise ValueError(ds)


def n_folds(ds, proto):
    f = json.load(open(os.path.join(HERE, f'{"STEW" if ds.startswith("STEW") else ds}.json')))[proto]
    return len(f[{'STEW-rest': 'rest-task', 'STEW-rating3': 'rating3'}[ds]] if ds.startswith('STEW') else f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('protocol', choices=['loso', 'kfold'])
    ap.add_argument('model', choices=MODELS)
    ap.add_argument('--tier', type=int, required=True, help='queue order: tier 1 runs first')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--folds', type=int, nargs='+', default=None)
    a = ap.parse_args()
    pend = os.path.join(QUEUE, 'pending')
    os.makedirs(pend, exist_ok=True)
    os.makedirs(os.path.join(QUEUE, 'running'), exist_ok=True)
    n = 0
    for seed in a.seeds:
        for k in (a.folds if a.folds is not None else range(n_folds(a.dataset, a.protocol))):
            name = f'{a.dataset}__{a.protocol}__fold{k:03d}__{a.model}__s{seed}'
            run = os.path.join(WORK, 'runs', name)
            job = f'{a.tier}{PRIO[a.model]:02d}_{name}.sh'
            if os.path.exists(os.path.join(run, 'DONE')) or any(
                    n.endswith(f'_{name}.sh') for sub in ('pending', 'running') for n in os.listdir(os.path.join(QUEUE, sub))
                    if os.path.isdir(os.path.join(QUEUE, sub))):
                continue                                          # finished, queued or running already
            head = (f'#!/bin/bash\n# job: {name}\nset -o pipefail\nmkdir -p {q(run)}\nexport CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=2 '
                    f'MKL_NUM_THREADS=2 CBRAMOD_WEIGHTS={q(WEIGHTS)} LD_LIBRARY_PATH={q(NVML)}${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}\n'
                    f'echo "$(hostname) gpu $1 $(date -u +%FT%TZ)" > {q(run + "/host.txt")}\n')
            tail = (f'rc=$?\nrm -rf {q(run + "/ckpt")}; find {q(run)} -name "*.pth" -delete\n'
                    f'[ $rc -eq 0 ] && date -u +%FT%TZ > {q(run + "/DONE")}\nexit $rc\n')
            body = command(a.dataset, a.protocol, k, a.model, seed, run)
            open(os.path.join(pend, job), 'w').write(head + body + tail)
            n += 1
    print(f'queued {n} jobs: {a.dataset} {a.protocol} {a.model} seeds {a.seeds} (tier {a.tier})')


if __name__ == '__main__':
    main()
