"""EEGNet on BCI-IV-2a (the paper's SMR dataset) with the paper's own protocols and training (Lawhern et al. 2018, Sec. 2.2.1, 2.3).

  within  "four-fold blockwise cross-validation, where two of the four blocks are chosen to be the training set, one block as the
          validation set, and the final block as testing": each subject's 288 training-session trials (Table 1: 288 per subject) in four
          contiguous blocks of 72 in recording order; fold k tests block k, validates on block k + 1 (mod 4), trains on the other two.
  within-both  the same four blocks over both sessions (576 trials; blocks = the halves of the training and of the evaluation
          session): a second reading of the paper, which does not say which of a subject's trials the four blocks are cut from
          (Table 1 lists 288 trials per subject, one session)
  cross   "For each subject, select the training data from 5 other subjects at random to be the training set and the training data from
          the remaining 3 subjects to be the validation set. The test set remains the same as the original test set for the competition
          ... This process is repeated 10 times for each subject, creating 90 different folds." Repeat r draws the 5 / 3 subjects with
          numpy.random.default_rng([20261124, subject, r]) and seeds the model with r.
Training: "the Adam optimizer, using default parameters ... minimizing the categorical cross-entropy loss function. We run 500 training
iterations (epochs) and perform validation stopping, saving the model weights which produced the lowest validation set loss"; dropout 0.5
within-subject, 0.25 cross-subject; EEGNet-F1,D with F2 = F1 * D, temporal kernel 32 samples for SMR, max norm 1 on the depthwise
(spatial) filters and 0.25 on the dense layer (Table 2). The batch size is not given in the paper; 16 is the authors' example script's
(arl-eegmodels, examples/ERP.py). Adam's defaults are Keras' (lr 0.001, betas 0.9 / 0.999, epsilon 1e-7). Model: braindecode 1.8.1's
EEGNet (the repository's pinned methods/eegnet/upstream), whose batch norm (eps 1e-3, momentum 0.01) and max-norm layers follow the Keras
model. No class weights (the classes are balanced, as the paper notes for SMR).

Every epoch's training loss, validation loss and accuracy and test accuracy are kept, so other selection rules can be checked offline.

usage: python run.py --protocol within|cross --subject S --variant 8,2|4,2 [--seed N] --data smr128.npz --out DIR
       (within: the 4 folds of one subject and seed; cross: the 10 repeats of one held-out subject)
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from braindecode.models import EEGNet

EPOCHS, BATCH = 500, 16


def build(variant, drop, seed):
    torch.manual_seed(seed)
    f1, d = map(int, variant.split(','))
    return EEGNet(n_chans=22, n_outputs=4, n_times=256, F1=f1, D=d, kernel_length=32, drop_prob=drop,
                  final_layer_with_constraint=True, norm_rate=0.25)


@torch.no_grad()
def evaluate(model, X, y, dev, bs=512):
    model.eval()
    logits = torch.cat([model(X[i:i + bs].to(dev)) for i in range(0, len(X), bs)])
    loss = nn.functional.cross_entropy(logits, y.to(dev)).item()
    return loss, (logits.argmax(1).cpu() == y).float().mean().item(), logits.argmax(1).cpu().numpy()


def train(Xtr, ytr, Xva, yva, Xte, yte, variant, drop, seed, dev):
    np.random.seed(seed)
    model = build(variant, drop, seed).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-7)
    Xtr, ytr, Xva, yva, Xte, yte = (torch.from_numpy(a) for a in (Xtr, ytr, Xva, yva, Xte, yte))
    g = torch.Generator().manual_seed(seed)
    best, state, curves = np.inf, None, {k: [] for k in ('train_loss', 'val_loss', 'val_acc', 'test_acc')}
    for ep in range(EPOCHS):
        model.train()
        perm, losses = torch.randperm(len(Xtr), generator=g), []
        for i in range(0, len(Xtr), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(Xtr[idx].to(dev)), ytr[idx].to(dev))
            loss.backward()
            opt.step()
            losses.append(loss.item())
        vl, va, _ = evaluate(model, Xva, yva, dev)
        _, ta, _ = evaluate(model, Xte, yte, dev)
        for k, v in zip(curves, (float(np.mean(losses)), vl, va, ta)):
            curves[k].append(v)
        if vl < best:                                    # Keras ModelCheckpoint(monitor='val_loss', save_best_only=True)
            best, best_ep = vl, ep
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    _, acc, pred = evaluate(model, Xte, yte, dev)
    return dict(best_epoch=best_ep + 1, val_loss=best, test_acc=acc, pred=pred.tolist()), curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--protocol', choices=['within', 'within-both', 'cross'], required=True)
    ap.add_argument('--subject', type=int, required=True)
    ap.add_argument('--variant', default='8,2')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    z = np.load(a.data)
    s = a.subject
    tag = f'{a.protocol}_S{s}_EEGNet-{a.variant.replace(",", "-")}' + (f'_seed{a.seed}' if a.protocol != 'cross' else '')
    os.makedirs(a.out, exist_ok=True)
    res, curves, t0 = [], {}, time.time()
    if a.protocol in ('within', 'within-both'):
        X, y = z[f'X_{s}T'], z[f'y_{s}T']
        if a.protocol == 'within-both':
            X, y = np.concatenate([X, z[f'X_{s}E']]), np.concatenate([y, z[f'y_{s}E']])
        n = len(y)
        blocks = np.array_split(np.arange(n), 4)
        for k in range(4):
            te, va = blocks[k], blocks[(k + 1) % 4]
            tr = np.setdiff1d(np.arange(n), np.concatenate([te, va]))
            r, c = train(X[tr], y[tr], X[va], y[va], X[te], y[te], a.variant, 0.5, 1000 * a.seed + k, dev)
            res.append(dict(fold=k, n_train=len(tr), **r))
            curves[f'fold{k}'] = c
            print(f'{tag} fold {k}: best epoch {r["best_epoch"]}, test acc {r["test_acc"]:.4f}', flush=True)
    else:
        others = [o for o in range(1, 10) if o != s]
        for rep in range(10):
            perm = np.random.default_rng([20261124, s, rep]).permutation(others)
            trs, vas = sorted(perm[:5].tolist()), sorted(perm[5:].tolist())
            Xtr = np.concatenate([z[f'X_{o}T'] for o in trs])
            ytr = np.concatenate([z[f'y_{o}T'] for o in trs])
            Xva = np.concatenate([z[f'X_{o}T'] for o in vas])
            yva = np.concatenate([z[f'y_{o}T'] for o in vas])
            r, c = train(Xtr, ytr, Xva, yva, z[f'X_{s}E'], z[f'y_{s}E'], a.variant, 0.25, rep, dev)
            res.append(dict(repeat=rep, train_subjects=trs, val_subjects=vas, **r))
            curves[f'repeat{rep}'] = c
            print(f'{tag} repeat {rep}: train {trs} val {vas}: best epoch {r["best_epoch"]}, test acc {r["test_acc"]:.4f}', flush=True)
    json.dump(dict(protocol=a.protocol, subject=s, variant=a.variant, seed=a.seed, results=res, seconds=round(time.time() - t0),
                   device=torch.cuda.get_device_name(0) if dev == 'cuda' else 'cpu'), open(os.path.join(a.out, tag + '.json'), 'w'))
    np.savez_compressed(os.path.join(a.out, tag + '_curves.npz'),
                        **{f'{k}__{m}': np.array(v, np.float32) for k, c in curves.items() for m, v in c.items()})


if __name__ == '__main__':
    main()
