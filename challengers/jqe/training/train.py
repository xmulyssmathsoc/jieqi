"""Distil JQE's quantized front end and floating evaluation head from deal-disjoint search and game targets."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from scipy.special import expit

from data import extract

KEYS=("deep","short","expert","selfplay")
MIX=np.array([0.35,0.20,0.25,0.20])
SEED=402619


class Jqn:
    def __init__(self,path):
        self.raw=path.read_bytes()
        self.sha=hashlib.sha256(self.raw).hexdigest()
        if self.raw[:4]!=b"JQN1" or struct.unpack_from("<5If",self.raw,4)!=(1,1470,256,16,32,400.0):
            raise ValueError("Expected a 256-16-32 JQE network")
        self.offset=28+4*((1470+1)*(256+1)+16*(512+1))
        self.params=np.frombuffer(self.raw[self.offset:],dtype="<f4").copy()
        if len(self.params)!=577: raise ValueError("Bad JQN tail")
    @staticmethod
    def parts(v):
        return v[:512].reshape(32,16),v[512:544],v[544:576],v[576]
    def bytes(self,params):
        return self.raw[:self.offset]+params.astype("<f4").tobytes()


def cp(data,params):
    w,b,v,c=Jqn.parts(params)
    return (np.clip(data[:,:16]@w.T+b,0,1)@v+c+data[:,16])*400


def evaluate(data,sets,params,fold):
    out={}
    for key in KEYS:
        rows=sets[key]
        sel=rows["fold"]==fold
        y=rows["y"][sel]
        pred=search_cp(data[rows["i"][sel]],params)
        error=expit(pred/430)-y
        out[key]=dict(n=int(sel.sum()),mse=float(np.mean(error**2)),
                      bias=float(np.mean(error)),max_model_score=float(np.abs(pred).max()))
    return out


def search_cp(data,params):
    return np.trunc(np.clip(cp(data,params),-29499,29499))


def aggregate(metrics):
    return float(sum(p*metrics[k]["mse"] for p,k in zip(MIX,KEYS)))


def quant(params,base,shrink):
    if not shrink: return base.copy()
    # Store a reproducible fixed-grid float32 head. JQE loads its first layer and
    # transformer through the original integer quantization path.
    return (np.rint((base+shrink*(params-base))*16384)/16384).astype("f4")


def fit(data,sets,base,mode,validfold,stop,callback=None):
    pr=np.random.default_rng(SEED)
    eligible={k:t[t["fold"]<=validfold] for k,t in sets.items()}
    pos=base.copy()
    mw=np.zeros_like(pos)
    vw=np.zeros_like(pos)
    for step in range(1,stop+1):
        batch=[eligible[k][pr.integers(len(eligible[k]),size=round(768*share))] for k,share in zip(KEYS,MIX)]
        ix=np.concatenate([g["i"] for g in batch])
        target=np.concatenate([g["y"] for g in batch])
        sample=data[ix]
        x=sample[:,:16]
        w,b,v,c=Jqn.parts(pos)
        z=x@w.T+b
        a=np.clip(z,0,1)
        score=(a@v+c+sample[:,16])*(400/430)
        probability=expit(score)
        # Mixture of Brier and light logistic loss keeps saturated, confidently
        # wrong positions trainable without changing the label scale.
        d=(probability-target)*(2*probability*(1-probability)+0.08)*(400/430)/len(ix)
        dl=(d[:,None]*v)*((z>0)&(z<1))
        grad=np.r_[(dl.T@x).ravel(),dl.sum(axis=0),a.T@d,d.sum()]
        grad+=0.00007*(pos-base)
        if mode=="output": grad[:544]=0
        mw=0.9*mw+0.1*grad
        vw=0.995*vw+0.005*grad**2
        rate=0.0032/(1+step/950)
        pos-=rate*(mw/(1-0.9**step))/(np.sqrt(vw/(1-0.995**step))+1e-7)
        if callback and step in (80,200,400,800):
            callback(step,pos)
    return pos


def train(args):
    base=Jqn(args.base)
    data=np.load(args.work/(args.tag+".npy"))
    with np.load(args.work/"targets.npz") as f:
        sets={k:f[k] for k in KEYS}
    native_delta=float(np.max(np.abs(search_cp(data,base.params)-data[:,17])))
    if native_delta>1:
        raise ValueError(f"Base native inference differs by {native_delta} cp")
    initial=evaluate(data,sets,base.params,1)
    trials=[dict(mode="base",steps=0,shrink=0,weighted_inner=aggregate(initial),inner=initial)]
    for mode in ("output","head"):
        def check(step,p):
            for shrink in (0.35,0.7,1.0):
                metrics=evaluate(data,sets,quant(p,base.params,shrink),1)
                trials.append(dict(mode=mode,steps=step,shrink=shrink,weighted_inner=aggregate(metrics),inner=metrics))
        fit(data,sets,base.params,mode,0,800,check)
    choice=min(trials,key=lambda t:t["weighted_inner"])
    params=fit(data,sets,base.params,choice["mode"],1,choice["steps"])
    final=quant(params,base.params,choice["shrink"])
    raw=base.bytes(final)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_bytes(raw)
    # Validate the recovered portable model by loading its float32 bytes via JQE
    # again, checking the frozen quantized hidden activations and raw CP output.
    fens=gzip.open(args.work/"fens.txt.gz","rb").read()
    second=extract(args.extractor,args.out,fens)
    if not np.array_equal(second[:,:17],data[:,:17]):
        raise ValueError("Frozen JQE quantized front end changed")
    exact_error=float(np.max(np.abs(search_cp(data,final)-second[:,17])))
    if exact_error>1:
        raise ValueError(f"Trained native inference differs by {exact_error} cp")
    def native(can):
        result={}
        for k,t in sets.items():
            use=t["fold"]==2
            y=t["y"][use]
            score=can[t["i"][use],17]
            err=expit(score/430)-y
            result[k]=dict(n=int(use.sum()),mse=float(np.mean(err**2)),bias=float(np.mean(err)))
        return result
    report=dict(algorithm="uniform-step Adam on clipped ReLU head with fixed JQE quantized inputs",
                train_seed=SEED,source_weights=dict(zip(KEYS,MIX.tolist())),steps=choice["steps"],shrink=choice["shrink"],
                mode=choice["mode"],inner=choice["inner"],base_inner=initial,trials=trials,
                baseline_native_held=native(data),student_native_held=native(second),
                base_sha256=base.sha,model_sha256=hashlib.sha256(raw).hexdigest(),native_positions=len(data),
                max_python_vs_native_cp=exact_error,base_max_python_vs_native_cp=native_delta,
                unchanged_prefix_bytes=base.offset,tail_float32_hex=final.astype("<f4").tobytes().hex())
    args.profile.write_text(json.dumps(report,indent=2)+"\n")
    print(base.sha,report["model_sha256"],choice["mode"],choice["steps"],choice["shrink"])
    print({k:(report["baseline_native_held"][k]["mse"],report["student_native_held"][k]["mse"]) for k in KEYS})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("base","profile","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--work",type=Path)
    p.add_argument("--tag",choices=["it014","xpl"])
    p.add_argument("--extractor",type=Path)
    a=p.parse_args()
    if a.work:
        train(a)
    else:
        m=json.loads(a.profile.read_text())
        net=Jqn(a.base)
        if net.sha!=m["base_sha256"]: raise ValueError("Wrong version of the JQE base")
        payload=net.bytes(np.frombuffer(bytes.fromhex(m["tail_float32_hex"]),dtype="<f4"))
        if hashlib.sha256(payload).hexdigest()!=m["model_sha256"]: raise ValueError("Wrong restored network")
        a.out.parent.mkdir(exist_ok=True,parents=True)
        a.out.write_bytes(payload)
        print(m["model_sha256"],a.out)


if __name__=="__main__":
    main()
