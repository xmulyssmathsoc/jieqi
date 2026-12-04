#!/usr/bin/env python3
"""Fit piece-square embeddings to reproduce the teacher's dynamic threat-feature activations."""
import argparse
import gzip
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.sparse import csr_matrix

from dataset import Hnn, extract

SIZE=1440
FT_DTYPE=np.dtype([('rows','<i2',(32,)),('h','<i2',(128,))])


def patch_ft(raw, pairs, delta_file):
    """Add the learned threat surrogate to selected first-half transformer lanes."""
    out=bytearray(raw)
    width=len(pairs)*2
    offset=40+2*width
    ft=np.frombuffer(out, '<i2', count=8670*width, offset=offset).reshape(8670,width)
    delta=np.load(delta_file)['delta']
    for j, pair in enumerate(pairs):
        if pair < 128:
            ft[:8640,j]=np.clip(ft[:8640,j].astype('i4')+delta[:,pair],-32767,32767)
    return bytes(out)


def design(rows):
    nz=rows>=0
    i,j=np.nonzero(nz)
    return csr_matrix((np.ones(len(j)),(i,rows[nz]%SIZE)),shape=(len(rows),SIZE))


def estimate(x, targets, penalty):
    gram=(x.T@x).toarray()
    gram.flat[::1+len(gram)] += penalty
    return solve(gram,x.T@targets,assume_a='pos')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--extractor',type=Path,required=True)
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--base',type=Path,required=True)
    ap.add_argument('--delta',type=Path,required=True)
    args=ap.parse_args()
    data=np.load(args.data/'full.npz')
    fens=gzip.open(args.data/'fens.txt.gz','rt').read().splitlines()
    train=np.repeat(data['train'],2)
    teacher=Hnn(args.base)
    pairs=list(range(384))
    raw=teacher.materialize({'pairs':pairs,'threats':False})
    stripped=args.data/'stripped.hnn'
    stripped.write_bytes(raw)
    fen_text=('\n'.join(fens)+'\n').encode()
    def read(net):
        proc=subprocess.run([args.extractor,net,'--ft'],input=fen_text,stdout=subprocess.PIPE,check=True)
        return np.frombuffer(proc.stdout,FT_DTYPE)
    orig=read(args.base)
    bare=read(stripped)
    if not np.array_equal(orig['rows'],bare['rows']):
        raise ValueError('mismatched feature rows')
    rows=orig['rows']
    kb=rows[:,0]//SIZE
    x=design(rows)
    actual=orig['h'].astype('f4')-bare['h'].astype('f4')
    prior=estimate(x[train],actual[train],600)
    delta=np.empty((6,SIZE,128),dtype='<i2')
    metrics=[]
    for k in range(6):
        ix=(kb==k)&train
        local=x[ix]
        w=prior+estimate(local,actual[ix]-local@prior,400)
        delta[k]=np.clip(np.rint(w),-512,512)
        valid=(kb==k)&~train
        residual=actual[valid]-x[valid]@delta[k]
        metrics.append({'king_bucket':k,'rows':int(valid.sum()),
                        'before_rmse':float(np.mean(actual[valid]**2)**0.5),
                        'after_rmse':float(np.mean(residual**2)**0.5)})
    np.savez_compressed(args.delta,delta=delta.reshape(-1,128))
    corrected=args.data/'corrected.hnn'
    corrected.write_bytes(patch_ft(raw,pairs,args.delta))
    rec=extract(args.extractor,corrected,fens)
    np.save(args.data/'corrected.npy',rec['x'])
    args.delta.with_suffix('.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print(metrics)


if __name__=='__main__':
    main()
