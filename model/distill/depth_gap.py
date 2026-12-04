#!/usr/bin/env python3
"""Learn the difference between deep and short AB searches at the native network output."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from scipy.special import expit
from dataset import Hnn
from fit import forward, stats


def patch_output(raw, profile):
    width = struct.unpack_from('<I', raw, 12)[0]
    offset = 40 + (8671*width)*2 + 8670*16*4
    stride = 64 + width*16 + 1188
    modified = bytearray(raw)
    for b, output in enumerate(profile['output']):
        final = offset + (b+1)*stride - 36
        struct.pack_into('<i32b', modified, final, output['bias'], *output['weight'])
    return bytes(modified)


def latent(fc1, tail):
    a=np.zeros((len(fc1),32),dtype='i4')
    z=np.clip(fc1[:,:15].astype('i8'),-32768,32767)
    a[:,:15]=np.minimum((z*z)>>19,127)
    a[:,15:30]=np.clip(fc1[:,:15]>>6,0,127)
    bias=tail[:128].view('<i4')
    weights=tail[128:1152].view('i1').reshape(8,32,4).transpose(1,0,2).reshape(32,32)
    return np.clip((a@weights.astype('i4').T+bias)>>6,0,127)


def metrics(diff, observed, short):
    prob = expit((short+diff)/430)-expit(observed/430)
    return {'n': len(diff), 'mae':float(np.mean(np.abs(short+diff-observed))),
            'prob_mse':float(np.mean(prob**2))}


def load_labels(path):
    with path.open() as stream:
        return {r['i']:r for r in map(json.loads,stream)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('base','short','deep','data','out','net-out'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    short = load_labels(args.short)
    deep = load_labels(args.deep)
    ix=np.array(sorted(i for i,r in deep.items() if i in short and r['type']==short[i]['type']=='cp'
                       and abs(r['score'])<2500 and abs(short[i]['score'])<2500))
    s=np.array([short[i]['score'] for i in ix])
    d=np.array([deep[i]['score'] for i in ix])
    with np.load(args.data/'full.npz') as dataset:
        y,meta,bucket,train=[dataset[k][ix] for k in ('y','meta','bucket','train')]
    net=Hnn(args.base)
    factor=((935+meta[:,4]*93//5116)/1024)*(218-np.minimum(meta[:,5],120))/176/16
    actual=d-s
    adj=np.zeros(len(ix))
    output=[]
    for b in range(16):
        active=bucket==b
        x=latent(y[active],net.tails[b]).astype(float)
        tr=train[active]
        tail=net.tails[b][-36:]
        bias=int(tail[:4].view('<i4')[0])
        weight=tail[4:].view('i1').astype('i4')
        if tr.sum()>=35:
            X=x[tr]
            # Score units far outside the normal material scale are volatile.
            target=np.clip(actual[active][tr],-300,300)/factor[active][tr]
            penalty=600000
            centered=X-X.mean(0)
            covariance=centered.T@centered
            covariance.flat[::33]+=penalty
            delta=np.linalg.solve(covariance,centered.T@(target-target.mean()))
            new=np.clip(np.rint(weight+0.65*delta),-127,127).astype('i4')
            shift=int(np.rint((target.mean()*.65)*len(X)/(len(X)+100) - X.mean(0)@(new-weight)))
            adj[active]=(x@(new-weight)+shift)*factor[active]
            bias+=shift
            weight=new
        output.append({'bias':bias,'weight':weight.tolist()})
    val=~train
    report={'short_sha256':hashlib.sha256(args.short.read_bytes()).hexdigest(),
            'deep_sha256':hashlib.sha256(args.deep.read_bytes()).hexdigest(),'train':int(train.sum()),
            'base_validation':metrics(np.zeros(val.sum()),d[val],s[val]),
            'tuned_validation':metrics(adj[val],d[val],s[val])}
    with np.load(args.data/'full.npz') as dataset:
        valid=~dataset['train']
        y0,b0,m0=[dataset[k][valid] for k in ('y','bucket','meta')]
    predicted=np.empty(len(m0))
    for b,item in enumerate(output):
        ids=b0==b
        out_tail=net.tails[b].copy()
        encoded=struct.pack('<i32b',item['bias'],*item['weight'])
        out_tail[-36:]=np.frombuffer(encoded,dtype='u1')
        predicted[ids],_=forward(y0[ids],out_tail,m0[ids])
    profile={'version':1,'pairs':list(range(384)),'threats':True,'output':output,'depth_gap':report,
             'distillation':{'final_validation':stats(predicted-m0[:,1])}}
    args.out.write_text(json.dumps(profile,separators=(',',':'))+'\n')
    raw=patch_output(net.materialize(profile),profile)
    args.net_out.write_bytes(raw)
    print(report,hashlib.sha256(raw).hexdigest())


if __name__=='__main__':
    main()
