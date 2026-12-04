"""Quantization-aware JQE value distillation with a fixed 256-wide feature transformer."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from data import extract
from train import Jqn

KEYS=("deep","short","expert","selfplay","dense")
MIX=np.array([0.25,0.16,0.20,0.16,0.23])
PREFIX=28+4*1471*257
SEED=21612842


def pieces(w):
    return w[:8192].reshape(16,512), w[8192:8208], *Jqn.parts(w[8208:])


def effective(first):
    maximum=np.max(np.abs(first),axis=1,keepdims=True)
    scale=np.divide(127,maximum,out=np.ones_like(maximum),where=maximum>0)
    v=first*scale
    # std::lround, as in the pinned JQE loader.
    quant=np.sign(v)*np.floor(np.abs(v)+0.5)
    return quant/scale


def infer(x,ps,p):
    w1,b1,w2,b2,v,c=pieces(p)
    a=np.clip(x @ effective(w1).T+b1,0,1)
    h=np.clip(a @ w2.T+b2,0,1)
    return (h @ v+c+ps)*400


def rates(score,sets,fold):
    info={}
    for k,rec in sets.items():
        m=rec["fold"]==fold
        err=expit(score[rec["i"][m]]/430)-rec["y"][m]
        info[k]=dict(n=int(m.sum()),mse=float(np.mean(err**2)),mean_error=float(err.mean()))
    return info


def check(x,ps,sets,par,fold,base=None):
    score=np.zeros(len(ps),dtype="f4")
    ids=np.unique(np.concatenate([r["i"][r["fold"]==fold] for r in sets.values()]))
    for i in range(0,len(ids),8192):
        ix=ids[i:i+8192]
        score[ix]=np.trunc(np.clip(infer(x[ix].astype("f4")/127,ps[ix],par),-29499,29499))
    report=rates(score,sets,fold)
    value=float(sum(weight*report[k]["mse"] for k,weight in zip(KEYS,MIX)))
    return value,report


def fixed(p,base,shrink):
    if not shrink: return base.copy()
    return (np.rint((base+shrink*(p-base))*32768)/32768).astype("f4")


def fit(x,ps,sets,base,allowed,steps,callback=None):
    rng=np.random.default_rng(SEED)
    subsets=[sets[k][sets[k]["fold"]<=allowed] for k in KEYS]
    val=base.copy()
    first=np.zeros_like(val)
    second=np.zeros_like(val)
    layer_rates=np.ones_like(val)
    layer_rates[:8208]=0.23
    for step in range(1,steps+1):
        sample=[r[rng.integers(len(r),size=round(768*s))] for r,s in zip(subsets,MIX)]
        i=np.concatenate([a["i"] for a in sample])
        y=np.concatenate([a["y"] for a in sample])
        inp=x[i].astype("f4")/127
        w1,b1,w2,b2,v,c=pieces(val)
        z1=inp @ effective(w1).T+b1
        a=np.clip(z1,0,1)
        z2=a @ w2.T+b2
        h=np.clip(z2,0,1)
        prob=expit((h @ v+c+ps[i])*(400/430))
        err=(prob-y)*(2*prob*(1-prob)+0.08)*(400/430)/len(i)
        dz2=err[:,None]*v*((z2>0)&(z2<1))
        dz1=(dz2 @ w2)*((z1>0)&(z1<1))
        grad=np.r_[(dz1.T @ inp).ravel(),dz1.sum(axis=0),(dz2.T@a).ravel(),dz2.sum(axis=0),h.T@err,err.sum()]
        grad+=0.00015*(val-base)
        first=0.9*first+0.1*grad
        second=0.995*second+0.005*grad**2
        lr=0.0022/(1+step/1900)
        val-=lr*layer_rates*(first/(1-0.9**step))/(np.sqrt(second/(1-0.995**step))+1e-7)
        if callback and step in (150,450,1000,2200):
            callback(step,val)
    return val


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("base","profile","out"): p.add_argument(n,type=Path)
    p.add_argument("--work",type=Path)
    p.add_argument("--dense",type=Path)
    p.add_argument("--extractor",type=Path)
    args=p.parse_args()
    baseline=Jqn(args.base)
    base=np.frombuffer(baseline.raw[PREFIX:],dtype="<f4")
    if args.work:
        x=np.load(args.work/"it014-inputs.npy",mmap_mode="r")
        native=np.load(args.work/"it014.npy")
        ps=native[:,16]
        with np.load(args.work/"targets.npz") as d:
            sets={k:d[k] for k in d}
        with np.load(args.dense) as d:
            labels=expit(d["cp"].astype("f4")/430)
            sets["dense"]=np.rec.fromarrays((np.arange(len(labels),dtype="i4"),labels,d["fold"]),names="i,y,fold")
        probe=np.arange(0,len(native),29)
        original=np.trunc(infer(x[probe].astype("f4")/127,ps[probe],base))
        if np.max(np.abs(original-native[probe,17]))>1: raise ValueError("Quantized reference differs from native")
        val,metrics=check(x,ps,sets,base,1)
        trials=[dict(steps=0,shrink=0,weighted_inner=val,inner=metrics)]
        def record(step,weights):
            for shrink in (0.50,1.0):
                v,m=check(x,ps,sets,fixed(weights,base,shrink),1)
                trials.append(dict(steps=step,shrink=shrink,weighted_inner=v,inner=m))
        fit(x,ps,sets,base,0,2200,record)
        selected=min(trials,key=lambda t:t["weighted_inner"])
        trained=fit(x,ps,sets,base,1,selected["steps"])
        result=fixed(trained,base,selected["shrink"])
        raw=baseline.raw[:PREFIX]+result.tobytes()
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_bytes(raw)
        fens=gzip.open(args.work/"fens.txt.gz","rb").read()
        real=extract(args.extractor,args.out,fens)
        pred=np.empty(len(real),dtype="f4")
        for k in range(0,len(pred),8192):
            sl=slice(k,k+8192)
            pred[sl]=np.trunc(np.clip(infer(x[sl].astype("f4")/127,ps[sl],result),-29499,29499))
        err=int(np.max(np.abs(pred-real[:,17])))
        if err>1 or not np.array_equal(real[:,16],ps):
            raise ValueError(f"JQE forward pass failed consistency check, max {err}")
        data=dict(format=1,base_sha256=baseline.sha,model_sha256=hashlib.sha256(raw).hexdigest(),
                  unchanged_prefix_bytes=PREFIX,parameter_f32_hex=result.tobytes().hex(),seed=SEED,
                  source_mix=dict(zip(KEYS,MIX.tolist())),trials=trials,selected=selected,
                  native_positions=len(real),max_runtime_difference=err,
                  original_held=rates(native[:,17],sets,2),trained_held=rates(real[:,17],sets,2))
        args.profile.write_text(json.dumps(data,indent=2)+"\n")
        print(data["model_sha256"],selected["steps"],selected["shrink"])
        print({k:(data["original_held"][k]["mse"],data["trained_held"][k]["mse"]) for k in KEYS})
    else:
        model=json.loads(args.profile.read_text())
        if model["base_sha256"]!=baseline.sha: raise ValueError("Unexpected original JQN")
        raw=baseline.raw[:PREFIX]+bytes.fromhex(model["parameter_f32_hex"])
        if hashlib.sha256(raw).hexdigest()!=model["model_sha256"]: raise ValueError("Corrupt JQN profile")
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_bytes(raw)
        print(model["model_sha256"])


if __name__=="__main__":
    main()
