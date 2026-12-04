#!/usr/bin/env python3
"""Distil the released November NNUE's quantized FC1; optionally learn a searched-score correction."""
import argparse
import json
import hashlib
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'challengers' / 'compression'))
from student import Hnn


def forward(h, tails, meta):
    # Exact integer head-v1 inference, including the unactivated bypass unit.
    h = h.astype('i4')
    n = len(h)
    features=np.zeros((n,32), dtype='i4')
    c = np.clip(h[:,:15].astype('i8'), -32768, 32767)
    features[:,:15] = np.minimum((c*c) >> 19, 127)
    features[:,15:30] = np.clip(h[:,:15] >> 6,0,127)
    l2b=tails[:128].view('<i4')
    w=tails[128:1152].view('i1').reshape(8,32,4).transpose(1,0,2).reshape(32,32)
    second = features @ w.astype('i4').T + l2b
    output = np.clip(second >> 6,0,127) @ tails[1156:].view('i1').astype('i4') + tails[1152:1156].view('<i4')[0]
    pos = output + np.trunc(h[:,15].astype('f8')*9600/8128).astype('i4')
    nn=np.trunc((pos + meta[:,2])/16)
    scaled=np.trunc(nn * (935+meta[:,4]*93//5116)/1024)
    value=np.trunc(scaled*(218-np.minimum(meta[:,5],120))/176)
    return np.clip(value,-29507,29507), pos


def ridge(x, residual, penalty):
    mx = x.mean(axis=0)
    my = residual.mean(axis=0)
    a=x-mx
    gram=a.T@a
    gram.flat[::len(mx)+1] += penalty
    w=np.linalg.solve(gram,a.T@(residual-my))
    return w


def stats(diff):
    return dict(mae=round(float(np.abs(diff).mean()),3), rmse=round(float(np.sqrt(np.mean(diff**2))),3))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--net',type=Path,required=True)
    ap.add_argument('--profile',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--net-out',type=Path,required=True)
    ap.add_argument('--labels',type=Path)
    ap.add_argument('--activation',type=Path,help='full-width surrogate activation array')
    ap.add_argument('--ft-delta',type=Path,help='trained surrogate FT embeddings')
    ap.add_argument('--label-mix',type=float,default=0.25)
    a=ap.parse_args()
    teacher=Hnn(a.net)
    with np.load(a.data) as d:
        x,y,bucket,meta,train = [d[k] for k in ('x','y','bucket','meta','train')]
    profile=json.loads(a.profile.read_text())
    keep=np.array(profile['pairs'])
    if not profile['threats'] and keep.min()<128 and not a.activation:
        raise ValueError('teacher activations for threat-dependent rows cannot be used in a stripped student')
    cols=np.concatenate((keep,384+keep))
    if bool(a.activation) != bool(a.ft_delta):
        raise ValueError('provide activation and FT delta together')
    activations=np.load(a.activation) if a.activation else x
    supported=activations[:,cols].astype('f8')
    weights=teacher.heads[:,:,cols].astype('f8')
    biases=teacher.bias.astype('f8')
    rng=np.random.default_rng(4081721)
    common=rng.choice(np.flatnonzero(train), size=min(2500,int(train.sum())),replace=False)
    predictions=np.empty(len(x))
    old=y.astype('f8')
    scores={}
    for b in range(16):
        local=np.flatnonzero((bucket==b)&train)
        # Every stack has a different FC1 teacher; weakly populated stacks borrow
        # actual boards but recompute labels using that stack's original parameters.
        ix=np.concatenate((local,common))
        X=supported[ix]
        Y=x[ix].astype('f8')@teacher.heads[b].astype('f8').T+teacher.bias[b]
        prior=weights[b].T
        target=Y-X@prior
        update=ridge(X,target, penalty=15000)
        w=np.clip(np.rint(prior+update),-127,127)
        weights[b] = w.T
        biases[b] = np.rint(np.mean(Y-X@w,axis=0))
        idx=bucket==b
        if np.any(idx):
            deep, pos = forward(old[idx],teacher.tails[b],meta[idx])
            if np.max(np.abs(deep-meta[idx,1])) or np.max(np.abs(pos-meta[idx,3])):
                raise ValueError('Teacher inference did not exactly match the native engine')
            predictions[idx],_ = forward(supported[idx]@w+biases[b],teacher.tails[b],meta[idx])
    scores['fc1_validation']=stats(predictions[~train]-meta[~train,1])
    # Fitting the bypass to the remaining nonlinear parameter-quantization error
    # is possible without changing the timing or native format of the head.
    residual=meta[:,1]-predictions
    factor=(9600/8128/16)*((935+meta[:,4]*93//5116)/1024)*(218-np.minimum(meta[:,5],120))/176
    if a.labels:
        labels=[json.loads(l) for l in a.labels.open()]
        li=np.array([r['i'] for r in labels if r['type']=='cp'])
        lc=np.array([r['score'] for r in labels if r['type']=='cp'])
        tactical_tgt=np.zeros(len(x))
        known=np.zeros(len(x),dtype=bool)
        # A single position can be extremely volatile. Bound per-position updates
        # so a short horizon or a mate encoding cannot dominate the regressor.
        tactical_tgt[li]=np.clip(lc-meta[li,1],-400,400)
        known[li]=True
        scores['teacher_labels']=len(li)
        scores['labels_sha256']=hashlib.sha256(a.labels.read_bytes()).hexdigest()
        scores['search_validation_before']=stats((predictions[li]-lc)[~train[li]])
    for b in range(16):
        local=np.flatnonzero((bucket==b)&train)
        if len(local) < 150:
            continue
        X=supported[local]
        row=weights[b,15].copy()
        update=ridge(X,(residual[local]/factor[local])[:,None],penalty=80000)[:,0]
        offset=float(np.mean(residual[local]/factor[local]))
        if a.labels:
            ti=np.flatnonzero(known&train&(bucket==b))
            if len(ti)>=50:
                target=tactical_tgt[ti]/factor[ti]
                update+=a.label_mix*ridge(supported[ti],target[:,None],penalty=400000)[:,0]
                offset+=a.label_mix*float(target.mean())
        new=np.clip(np.rint(row+update),-127,127)
        biases[b,15] += np.rint(offset-X.mean(0)@(new-row))
        weights[b,15]=new
        idx=bucket==b
        predictions[idx],_=forward(supported[idx]@weights[b].T+biases[b],teacher.tails[b],meta[idx])
    scores['final_validation']=stats(predictions[~train]-meta[~train,1])
    if a.labels:
        scores['search_validation_after']=stats((predictions[li]-lc)[~train[li]])
    profile.update(heads=weights.astype(int).tolist(),bias=biases.astype(int).tolist(), distillation=scores)
    if a.ft_delta:
        profile['ft_correction'] = {'filename':a.ft_delta.name,'sha256':hashlib.sha256(a.ft_delta.read_bytes()).hexdigest()}
    a.out.write_text(json.dumps(profile,separators=(',',':'))+'\n')
    raw=teacher.materialize(profile)
    if a.ft_delta:
        from project_threats import patch_ft
        raw=patch_ft(raw,keep,a.ft_delta)
    a.net_out.parent.mkdir(exist_ok=True,parents=True)
    a.net_out.write_bytes(raw)
    print(a.out,hashlib.sha256(raw).hexdigest(),scores)


if __name__=='__main__':
    main()
