"""L-SeqSleepNet fold runs (add_jobs.py) -> test_preds.npz (y, pred) in each run directory, for tools/folds/collect.py.

Sleep-EDF: the released evaluate.py aggregation over each test night's overlapping 200-epoch sequences (../../sleepedf20-loso/code/
export_preds.py, as ../../sleepedf78-cbramod-split/code/collect.py); STEW: one 5-epoch sequence per recording, the argmax of each window's
score (as ../../stew-offlabel/code/collect.py). Needs hdf5storage (the tf115 env).   python export.py <FOLD_WORK>
"""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '../../sleepedf20-loso/code'))


def main():
    import hdf5storage
    from export_preds import SEQ_LEN, aggregate_mul
    work = sys.argv[1]
    for d in sorted(glob.glob(os.path.join(work, 'runs', '*__lseqsleepnet__s0'))):
        ret = os.path.join(d, 'test_ret.mat')
        if not os.path.exists(ret) or os.path.exists(os.path.join(d, 'test_preds.npz')):
            continue
        ds, proto, fold = os.path.basename(d).split('__')[:3]
        score = np.transpose(hdf5storage.loadmat(file_name=ret)['score'], (1, 0, 2))     # (seq len, sequences, classes)
        yt, yp = [], []
        if ds == 'SleepEDF':
            files = [(l.split('\t')[0], int(l.split('\t')[1])) for l in open(os.path.join(work, 'lists', ds, f'{proto}{fold[4:]}', 'test_list.txt')) if l.strip()]
            start = 0
            for path, n in files:
                yt.append(np.squeeze(np.array(hdf5storage.loadmat(file_name=path)['label'])).astype(int) - 1)
                yp.append(aggregate_mul(score[:, start:start + n - (SEQ_LEN - 1)]) - 1)
                start += n - (SEQ_LEN - 1)
            assert start == score.shape[1], (d, start, score.shape)
        else:
            task = 'rest-task' if ds == 'STEW-rest' else 'rating3'
            files = [l.split('\t')[0] for l in open(os.path.join(work, 'lists', f'STEW-{task}', f'{proto}{fold[4:]}', 'test_eeg.txt')) if l.strip()]
            assert score.shape[1] == len(files), (d, score.shape, len(files))
            for i, path in enumerate(files):
                yt.append(hdf5storage.loadmat(file_name=path)['label'].ravel().astype(int) - 1)
                yp.append(score[:, i].argmax(1))
        np.savez_compressed(os.path.join(d, 'test_preds.npz'), y=np.concatenate(yt).astype(np.int8), pred=np.concatenate(yp).astype(np.int8))
        print(os.path.basename(d), sum(map(len, yt)), 'epochs')


if __name__ == '__main__':
    main()
