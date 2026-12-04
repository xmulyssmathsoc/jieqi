#!/usr/bin/env python3
"""Compose November search-trained FC1 parameters with the long-clock experts' quantized tail."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from dataset import Hnn
from fit import forward


def labels(path):
    with path.open() as source:
        return {r['i']:r for r in map(json.loads, source)}


def probability(score):
    return expit(np.asarray(score)/430.)


def evaluate(heads, bias, tails, activations, meta, bucket):
    values = np.empty(len(bucket))
    for b in range(16):
        positions = bucket == b
        z = activations[positions] @ heads[b].astype('i4').T + bias[b]
        values[positions], _ = forward(z, tails[b], meta[positions])
    return probability(values)


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'fc1', 'tail', 'data', 'short', 'deep', 'out', 'net-out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    teacher = Hnn(args.base)
    features = json.loads(args.fc1.read_text())
    expert = json.loads(args.tail.read_text())
    if features['pairs'] != list(range(384)) or not features['threats']:
        raise ValueError('FC1 parent must preserve the entire original feature transformer')
    desired_weights = np.asarray(features['heads'], dtype='i4')
    desired_bias = np.asarray(features['bias'], dtype='i4')
    tails = [np.frombuffer(bytes.fromhex(s),dtype='u1') for s in expert['heads_hex']]
    if len(tails) != 16 or any(len(t)!=1188 for t in tails):
        raise ValueError('Incompatible expert heads')
    all_labels = labels(args.short)
    upgrades = labels(args.deep)
    all_labels.update(upgrades)
    indices = np.array(sorted(all_labels))
    deeper = np.array([i in upgrades for i in indices])
    candidate_labels = [all_labels[i] for i in indices]
    target = probability([r['score'] if r['type']=='cp' else np.sign(r['score'])*32000
                          for r in candidate_labels])
    with np.load(args.data/'full.npz') as dataset:
        x, meta, bucket, train = [dataset[k][indices] for k in ('x','meta','bucket','train')]
    x = x.astype('i4')
    def merge(alpha):
        heads = np.rint(teacher.heads + alpha*(desired_weights-teacher.heads)).astype('i1')
        biases = np.rint(teacher.bias + alpha*(desired_bias-teacher.bias)).astype('i4')
        return heads,biases
    trials = []
    train_weights = np.where(deeper[train],2,1)
    for alpha in (0., .25, .5, .75, 1.):
        heads, biases = merge(alpha)
        p = evaluate(heads,biases,tails,x[train],meta[train],bucket[train])
        train_loss = np.average((p-target[train])**2,weights=train_weights)
        trials.append({'alpha':alpha,'weighted_training_mse':float(train_loss)})
    selected = min(trials, key=lambda row:row['weighted_training_mse'])['alpha']
    heads,biases = merge(selected)
    def valid(h,b,t):
        p = evaluate(h,b,t,x[~train],meta[~train],bucket[~train])
        err = (p-target[~train])**2
        return {'short_or_long_mse':float(err.mean()), 'long_only_mse':float(err[deeper[~train]].mean())}
    report = {'trials':trials, 'selected_alpha':selected, 'training_positions':int(train.sum()),
              'validation_positions':int((~train).sum()), 'deep_validation':int((deeper & ~train).sum()),
              'hashes':{name:fingerprint(getattr(args,name)) for name in ('base','fc1','tail','short','deep')},
              'official_validation':valid(teacher.heads,teacher.bias,teacher.tails),
              'expert_validation':valid(teacher.heads,teacher.bias,tails),
              'composed_validation':valid(heads,biases,tails)}
    profile = {'version':1,'pairs':list(range(384)),'threats':True,'heads':heads.astype(int).tolist(),
               'bias':biases.tolist(),'tails_hex':expert['heads_hex'],'composition':report}
    args.out.write_text(json.dumps(profile,separators=(',',':'))+'\n')
    teacher.tails = tails
    raw = teacher.materialize(profile)
    args.net_out.write_bytes(raw)
    print(json.dumps(report),hashlib.sha256(raw).hexdigest())


if __name__=='__main__':
    main()
