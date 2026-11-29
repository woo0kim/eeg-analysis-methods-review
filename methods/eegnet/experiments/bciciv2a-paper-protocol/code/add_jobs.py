"""Queue the EEGNet paper-protocol runs for tools/run_queue.py: within-subject (9 subjects x seeds 0-2, 4 folds per job) and cross-subject
(9 held-out subjects, 10 repeats per job), for EEGNet-8,2 and EEGNet-4,2.

usage: python add_jobs.py <smr128.npz> <work dir> <queue dir> [python]     (python: torch + braindecode 1.8.1; default bd-labram env)
"""
import os
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
data, work, queue = (os.path.abspath(os.path.expanduser(p)) for p in sys.argv[1:4])
py = os.path.expanduser(sys.argv[4] if len(sys.argv) > 4 else '~/miniforge3/envs/bd-labram/bin/python')
q = shlex.quote
os.makedirs(os.path.join(queue, 'pending'), exist_ok=True)
os.makedirs(os.path.join(work, 'logs'), exist_ok=True)
jobs = [('cross', s, v, 0) for v in ('8,2', '4,2') for s in range(1, 10)] + \
       [(w, s, v, seed) for w in ('within', 'within-both') for v in ('8,2', '4,2') for seed in (0, 1, 2) for s in range(1, 10)]
for proto, s, v, seed in jobs:
    tag = f'{proto}_S{s}_EEGNet-{v.replace(",", "-")}' + (f'_seed{seed}' if proto != 'cross' else '')
    if os.path.exists(os.path.join(work, 'runs', tag + '.json')):
        continue
    cmd = (f'#!/bin/bash\nexport CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=2\n'
           f'{q(py)} -u {q(os.path.join(HERE, "run.py"))} --protocol {proto} --subject {s} --variant {v} --seed {seed} --data {q(data)} '
           f'--out {q(os.path.join(work, "runs"))} > {q(os.path.join(work, "logs", tag + ".log"))} 2>&1\n')
    open(os.path.join(queue, 'pending', f'105_EEGNetPaper_{tag}.sh'), 'w').write(cmd)
print('queued (finished runs skipped)')
