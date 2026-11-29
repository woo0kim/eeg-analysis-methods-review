"""BCI-IV-2a as the EEGNet paper prepared its SMR dataset (Lawhern et al. 2018, Sec. 2.1.4) -> smr128.npz.

  "The EEG data were originally recorded using 22 Ag/AgCl electrodes, sampled at 250 Hz and bandpass filtered between 0.5 and 100Hz.
   We resampled the timeseries to 128 Hz, and follow the same EEG pre-processing procedure as described in [32] (Schirrmeister et al.
   2017), using software that was provided by the authors. For both the training and test sets we epoched the data at [0.5, 2.5]
   seconds post cue onset" (Table 1: band-pass 4-40 Hz, 288 trials per subject, 4 classes).

Schirrmeister et al.'s procedure for this dataset (braindecode's original BCI IV 2a example): the 22 EEG channels in microvolts,
missing values replaced by the channel mean, a causal 3rd-order Butterworth band-pass (here 4-40 Hz, Table 1), then exponential moving
standardisation (factor_new 0.001, init_block_size 1000, eps 1e-4). Then the resampling to 128 Hz. Not stated in the paper and chosen here:
the order (filter and standardise at 250 Hz, then resample with a polyphase filter, 64/125), and the unit of processing (each of a
session's six 48-trial runs of the BNCI .mat files separately; the three EOG calibration runs are not used). All 288 trials of each session
are kept (the paper rejects none). A trial's cue is 2 s after its start (the BNCI 'trial' index), so the window is 2.5-4.5 s after it:
256 samples at 128 Hz.

usage: python prepare.py <dir with A01T.mat ... A09E.mat> <out.npz>      (scipy, numpy, braindecode 1.8.1 for the standardisation)
"""
import sys

import numpy as np
import scipy.io as sio
from scipy.signal import butter, lfilter, resample_poly

from braindecode.preprocessing import exponential_moving_standardize

FS, FS_OUT, BAND, T0, T1 = 250, 128, (4.0, 40.0), 2.5, 4.5


def session(path):
    runs = sio.loadmat(path, squeeze_me=True, struct_as_record=False)['data']
    b, a = butter(3, BAND, btype='bandpass', fs=FS)
    X, y = [], []
    for r in runs:
        trials = np.atleast_1d(r.trial)
        if trials.size == 0:                      # EOG calibration runs
            continue
        x = r.X[:, :22].T.astype(np.float64)      # (22, samples), microvolts
        mean = np.nanmean(x, axis=1, keepdims=True)
        x = np.where(np.isnan(x), mean, x)
        x = lfilter(b, a, x, axis=1)
        x = exponential_moving_standardize(x, factor_new=1e-3, init_block_size=1000, eps=1e-4)
        x = resample_poly(x, 64, 125, axis=1)     # 250 -> 128 Hz
        for t, lab in zip(trials, np.atleast_1d(r.y)):
            s = int(round((t / FS + T0) * FS_OUT))
            X.append(x[:, s:s + int((T1 - T0) * FS_OUT)])
            y.append(int(lab) - 1)
    X, y = np.stack(X).astype(np.float32), np.array(y, np.int64)
    assert X.shape == (288, 22, 256) and np.bincount(y).tolist() == [72] * 4, (path, X.shape, np.bincount(y))
    return X, y


def main():
    src, out = sys.argv[1:3]
    arrays = {}
    for s in range(1, 10):
        for sess in 'TE':
            X, y = session(f'{src}/A{s:02d}{sess}.mat')
            arrays[f'X_{s}{sess}'], arrays[f'y_{s}{sess}'] = X, y
            print(f'A{s:02d}{sess}: {X.shape}, mean {X.mean():.3f}, sd {X.std():.3f}')
    np.savez_compressed(out, **arrays)


if __name__ == '__main__':
    main()
