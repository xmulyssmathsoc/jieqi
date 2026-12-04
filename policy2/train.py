"""Fit a regularized choice model on same-deal legal alternatives using Maskfish's exact features."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tarfile
import tempfile

import numpy as np
from scipy.optimize import minimize

from dataset import HERE, ROOT, restore, sha

DIM=6416
POINTER=ct.c_void_p
BASE=ROOT/'model/policy/order.json'
ARCHIVE=ROOT/'artifacts/maskfish-policy/corresponding-source.tar.gz'
# Probability mass first assigned to search budget, then teacher identity within budget.
FAMILY_MASS=np.array([.19,.11,.22,.13,.22,.13])


def compile_kernel(dest):
    with tempfile.TemporaryDirectory() as scratch:
        with tarfile.open(ARCHIVE,'r:gz') as tar:
            tar.extractall(scratch,filter='data')
        subprocess.run(['g++','-std=c++20','-O3','-DNDEBUG','-DPOLICY2_TRACE','-fPIC','-shared','-I',Path(scratch)/'src',
                        '-I',HERE,HERE/'objective.cpp','-o',dest],check=True)


class Corpus:
    def __init__(self,raw,library):
        self.so=ct.CDLL(str(library.resolve()))
        self.so.open_corpus.argtypes=[POINTER,ct.c_size_t];self.so.open_corpus.restype=POINTER
        self.so.objective.argtypes=[POINTER]*5;self.so.objective.restype=ct.c_double
        self.so.close_corpus.argtypes=[POINTER]
        self.handle=self.so.open_corpus(ct.c_char_p(raw),len(raw))
        if not self.handle: raise ValueError('Corrupt choice groups')
        groups=[]; at=0
        while at<len(raw):
            seed,meta,count,label=struct.unpack_from('<4H',raw,at)
            groups.append((seed,meta&3,(meta>>2)&255,meta>>10,count,label));at+=8+8*count
        self.groups=np.asarray(groups,dtype='i4')
        self.fold=self.groups[:,1]
        tier=self.groups[:,3];self.family=np.select([tier<4,tier<8],[tier,4],default=5)
        self.tier=tier

    def close(self):self.so.close_corpus(self.handle)

    def quality(self,mask):
        weights=np.zeros(len(mask))
        for family,mass in enumerate(FAMILY_MASS):
            keep=mask&(self.family==family)
            if not keep.any(): raise ValueError('A teacher stratum has no example')
            weights[keep]=mass/keep.sum()
        return weights

    def fit(self,base,mask,steps,trace):
        weights=self.quality(mask)
        # Anchor inherently redundant location tables more strongly than aggregate tactical predicates.
        penalty=np.full(DIM,0.00011)
        penalty[:2248]=.00022
        averaged=np.zeros(DIM)
        def loss(delta):
            theta=base+delta
            value=self.so.objective(self.handle,theta.ctypes.data,weights.ctypes.data,averaged.ctypes.data,None)
            return value+np.dot(penalty,delta**2),averaged+2*penalty*delta
        def checkpoint(theta):
            if len(history)%10==0:print('fit',len(history),'of',steps,flush=True)
            history.append(1)
        history=[]
        opt=minimize(loss,np.zeros(DIM),method='L-BFGS-B',jac=True,callback=checkpoint,
                     options={'maxiter':steps,'ftol':3.e-8,'gtol':2.e-6,'maxcor':8})
        trace.append(dict(iterations=int(opt.nit),evaluations=int(opt.nfev),loss=float(opt.fun),status=str(opt.message)))
        return opt.x

    def evaluate(self,theta,mask):
        values=np.zeros((len(mask),2))
        weights=self.quality(mask)
        self.so.objective(self.handle,np.ascontiguousarray(theta).ctypes.data,weights.ctypes.data,None,values.ctypes.data)
        def summary(selected,w):
            x=values[selected];w=w[selected];w=w/w.sum()
            return dict(groups=int(selected.sum()), choices=int(self.groups[selected,4].sum()),
                        nll=float(w@x[:,0]),top1_including_ties=float(w@(x[:,1]==1)), mrr=float(w@x[:,1]))
        return dict(equal_group=summary(mask,np.ones(len(mask))),quality_weighted=summary(mask,weights),
                    by_teacher=[summary(mask&(self.family==f),weights) for f in range(6)])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=ROOT/'.cache/policy2')
    p.add_argument('--out',type=Path,default=HERE/'weights.json')
    a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True)
    raw=restore(HERE/'choices');lib=a.work/'objective.so';compile_kernel(lib)
    ds=Corpus(raw,lib);del raw
    v1=json.loads(BASE.read_text());base=np.zeros(DIM);base[:2248]=np.asarray(v1['weights'])/256
    fitlog=[]
    first=ds.fit(base,ds.fold==0,70,fitlog)
    def blend(delta,shrink):return np.rint(256*(base+shrink*delta))/256
    trials=[]
    for shrink in (0.,.4,.7,1.):
        trials.append(dict(shrink=shrink,metrics=ds.evaluate(blend(first,shrink),ds.fold==1)))
    win=min(trials,key=lambda c:c['metrics']['quality_weighted']['nll'])
    delta=ds.fit(base,ds.fold<2,70,fitlog)
    final=blend(delta,win['shrink'])
    parent=ds.evaluate(base,ds.fold==2);held=ds.evaluate(final,ds.fold==2)
    quantized=np.rint(final*256).astype('i4')
    if np.abs(quantized).max()>32767: raise ValueError('Weight outside int16 range')
    result=dict(format=2,scale=256,weights=quantized.tolist(),source_sha256=sha((HERE/'dataset.json').read_bytes()),
                base_sha256=sha(BASE.read_bytes()),input_sha256=json.loads((HERE/'choices/manifest.json').read_text())['sha256'],
                features=12,dimensions=DIM,training=fitlog,split_deal_counts={str(f):int(len(np.unique(ds.groups[ds.fold==f,0]))) for f in (0,1,2)},
                split_group_counts={str(f):int((ds.fold==f).sum()) for f in (0,1,2)},
                quality_source_order=['300s JQE','300s historical AB','10s JQE it014','10s JQE xpl-r5','5000-node JQE it014','5000-node JQE xpl'],
                family_mass=FAMILY_MASS.tolist(),trials=trials,selected_shrink=win['shrink'],v1_held=parent,model_held=held)
    a.out.write_text(json.dumps(result,separators=(',',':'))+'\n')
    print('whole-deal held',parent['quality_weighted'],held['quality_weighted'],'model',sha(a.out.read_bytes()),flush=True)
    ds.close()


if __name__=='__main__':main()
