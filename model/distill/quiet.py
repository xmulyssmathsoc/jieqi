#!/usr/bin/env python3
"""Learn a symmetry-tied native bypass update from quiet, searched positions."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

from dataset import Hnn
from fit import forward
from train import SQUARE

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'arena'/'referee'))
from jieqi.native import NativeRules
from jieqi.setup import Color


def learn_clock(games):
    rows = []
    for source in sorted(games.glob('*/games.jsonl.gz')):
        for line in gzip.open(source,'rt'):
            game=json.loads(line)
            for ply, move in enumerate(game['moves']):
                if ply < 4 or (ply + game['pair']) % 3:
                    continue
                player=game['black' if ply%2 else 'red']
                score=move.get('s')
                keep=player=='jqe' and 'f60t8' in source.parent.name and score is not None
                rows.append((move['m'],score) if keep else None)
    return rows


def unpack(fen):
    cells = []
    ranks, side = fen.split()[:2]
    for row in reversed(ranks.split('/')):
        for ch in row:
            cells.extend('.'*int(ch) if ch.isdigit() else ch)
    if len(cells) != 90:
        raise ValueError(fen)
    return ''.join(cells), Color.RED if side=='w' else Color.BLACK


def examples(clock, labels, fens, rules, train):
    aids = np.flatnonzero(train)
    common = [i for i in aids if clock[i] is not None and i in labels and
              abs(clock[i][1]) < 1400 and abs(labels[i]['score']) < 1400 and
              labels[i]['type']=='cp']
    priors = np.array([clock[i][1] for i in common])
    gold = np.array([labels[i]['score'] for i in common])
    loss=lambda s: np.mean(np.logaddexp(0, (s*priors-gold)/120)+
                           np.logaddexp(0,-(s*priors-gold)/120))
    scale=minimize_scalar(loss, bounds=(0.4,2.0), method='bounded').x
    ix, target, weight, sources = [],[],[],[]
    for i in range(len(fens)):
        if i in labels:
            label=labels[i]
            if label['type'] != 'cp':
                continue
            move,score,w,name=label['move'],label['score'],5.,'AB'
        elif clock[i] is not None:
            move,score=clock[i]
            score,w,name=score*scale,1.,'jqe'
        else:
            continue
        if abs(score) > 2000:
            continue
        board,side=unpack(fens[i])
        if board[SQUARE[move[2:4]]]!='.' or rules.in_check(board,side):
            continue
        ix.append(i)
        target.append(score)
        weight.append(w)
        sources.append(name)
    return (np.asarray(ix),np.array(target),np.array(weight),np.asarray(sources),
            {'scale':float(scale),'matched_training_positions':len(common)})


def evaluate(values, targets):
    return {'n':len(targets), 'mae':float(np.abs(values-targets).mean()),
            'prob_mse':float(np.mean((expit(values/400)-expit(targets/400))**2))}


def weighted_ridge(x,y,weights,penalty):
    den=np.sqrt(weights)
    features=x*den[:,None]
    gram=features.T@features
    gram.flat[::1+len(gram)] += penalty
    return np.linalg.solve(gram,features.T@(y*den))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','games','base','labels','out','net-out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--upgrade-labels', type=Path,
                   help='replace matching positions with higher-node AB scores')
    a=p.parse_args()
    with np.load(a.data/'full.npz') as d:
        train,meta,x,bucket=[d[k] for k in ('train','meta','x','bucket')]
    fens=gzip.open(a.data/'fens.txt.gz','rt').read().splitlines()
    labels={r['i']:r for r in map(json.loads,a.labels.open())}
    if a.upgrade_labels:
        upgrade={r['i']:r for r in map(json.loads,a.upgrade_labels.open())}
        labels.update(upgrade)
    rules=NativeRules(ROOT/'arena'/'build'/'libjieqi_rules.so')
    ix,score,w,source,calib=examples(learn_clock(a.games),labels,fens,rules,train)
    X=x[ix,:384].astype(float)-x[ix,384:]
    S=meta[ix,1]
    wt=w*(0.35 + 0.65 / (1+(S/700)**2))
    factor=(9600/8128/16)*((935+meta[ix,4]*93//5116)/1024)*(218-np.minimum(meta[ix,5],120))/176
    # Bound the gradient of a single misjudged tactic and keep the original
    # playing-strength prior when soft labels and short-clock searches diverge.
    target=np.clip(score-S,-350,350)/factor
    it=train[ix]
    shared=weighted_ridge(X[it],target[it],wt[it],5e6)
    net=Hnn(a.base)
    heads=net.heads.copy()
    new=np.empty(len(ix))
    for b in range(16):
        use=it&(bucket[ix]==b)
        correction=shared + weighted_ridge(X[use],target[use]-X[use]@shared,wt[use],5e6)
        correction=np.rint(.6*correction)
        head=np.clip(heads[b,15].astype(float)+np.r_[correction,-correction],-127,127)
        heads[b,15]=head.astype('i1')
        ids=np.flatnonzero(bucket[ix]==b)
        new[ids],_=forward(x[ix[ids]].astype(float)@heads[b].astype(float).T+net.bias[b],net.tails[b],meta[ix[ids]])
    report={'training':int(it.sum()),'clock_scale':calib,'labels_sha256':hashlib.sha256(a.labels.read_bytes()).hexdigest()}
    if a.upgrade_labels:
        report['upgrade_labels_sha256']=hashlib.sha256(a.upgrade_labels.read_bytes()).hexdigest()
        report['upgraded_positions']=len(upgrade)
    for name in ('jqe','AB'):
        hold=(~it)&(source==name)
        report[name]={'base':evaluate(S[hold],score[hold]),'tuned':evaluate(new[hold],score[hold])}
    profile={'version':1,'pairs':list(range(384)),'threats':True,'heads':heads.astype(int).tolist(),
             'bias':net.bias.tolist(),'quiet_training':report}
    a.out.write_text(json.dumps(profile,separators=(',',':'))+'\n')
    raw=net.materialize(profile)
    a.net_out.write_bytes(raw)
    print(json.dumps(report),hashlib.sha256(raw).hexdigest())


if __name__=='__main__':
    main()
