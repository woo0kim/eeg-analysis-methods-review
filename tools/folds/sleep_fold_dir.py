"""A Sleep-EDF dataset directory for one LOSO / K-fold fold: the shared pipeline's processed_seq20 (seq/, labels/ as symlinks) with
the fold's split.json, which finetune-sleepedf's loader reads (sleepedf_dataset.py). Idempotent.

usage: python sleep_fold_dir.py <loso|kfold> <fold> <processed_seq20> <out_dir>
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
proto, fold, src, out = sys.argv[1], int(sys.argv[2]), os.path.abspath(sys.argv[3]), sys.argv[4]
f = json.load(open(os.path.join(HERE, 'SleepEDF.json')))[proto][fold]
os.makedirs(out, exist_ok=True)
for d in ('seq', 'labels'):
    link = os.path.join(out, d)
    if not os.path.islink(link):
        os.symlink(os.path.join(src, d), link)
tmp = os.path.join(out, f'split.json.{os.getpid()}')
json.dump({p: [int(s) for s in f[p]] for p in ('train', 'val', 'test')}, open(tmp, 'w'), indent=1)
os.replace(tmp, os.path.join(out, 'split.json'))
print(f'Sleep-EDF {proto} fold {fold}: {len(f["train"])} / {len(f["val"])} / {len(f["test"])} subjects -> {out}')
