"""Restore per-material search scale in a quiet-move ranking net using training positions only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from refit_head import Hnn, arrays, forward, packed, search_probability


def setup(net, parent, rank, shrink, scales, offsets):
    heads=net.heads.astype("i4")
    bias=net.bias.copy()
    tails=[]
    for b, q in enumerate(np.asarray(rank["weights"])):
        t=np.frombuffer(bytes.fromhex(parent["heads_hex"][b]),dtype="u1")
        lb,w,fb,fw=arrays(t)
        first=np.clip(np.rint(heads[b,15]+shrink*q[:768]),-128,127)
        last=np.clip(np.rint(fw.astype("i4")+shrink*q[768:]),-128,127)
        heads[b,15]=np.clip(np.rint(scales[b]*first),-128,127)
        bias[b,15]=round(scales[b]*bias[b,15])
        tails.append(packed(lb,w,round(scales[b]*fb+offsets[b]),np.clip(np.rint(scales[b]*last),-128,127)))
    return heads,bias,tails


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("teacher","parent","rank","profile","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--data",type=Path)
    p.add_argument("--shallow",type=Path)
    p.add_argument("--deep",type=Path)
    a=p.parse_args()
    net=Hnn(a.teacher)
    parent,rank=[json.loads(f.read_text()) for f in (a.parent,a.rank)]
    if a.data:
        with np.load(a.data) as d:
            train=d["train"]
            all_train=np.flatnonzero(train)
            x=d["x"][train].astype("f4")
            meta=d["meta"][train]
            h=d["y"][train]
            bucket=d["bucket"][train]
        target_sets=[]
        for file in (a.shallow,a.deep):
            rows=[json.loads(s) for s in file.read_text().splitlines()]
            rows=[r for r in rows if train[r["i"]]]
            ids=np.searchsorted(all_train,[r["i"] for r in rows])
            tgt=np.asarray([r["score"] if r["type"]=="cp" else 32000*np.sign(r["score"]) for r in rows])
            target_sets.append((ids,search_probability(tgt)))
        def infer(params,scales):
            heads,bias,tails=params
            positions=np.zeros(len(meta))
            cp=np.zeros(len(meta))
            for b in range(16):
                sel=bucket==b
                if not sel.any(): continue
                local=h[sel].copy()
                local[:,15] += (x[sel] @ (heads[b,15]-net.heads[b,15]).astype("f4") +
                                bias[b,15]-net.bias[b,15]).astype("i4")
                m=meta[sel].copy()
                m[:,2]=np.rint(m[:,2]*scales[b]).astype("i4")
                cp[sel],positions[sel]=forward(local,tails[b],m)
            return cp,positions+meta[:,2]*np.asarray(scales)[bucket]
        ones=np.ones(16)
        zeros=np.zeros(16)
        base_cp,base_raw=infer(setup(net,parent,rank,0,ones,zeros),ones)
        weight=(4*search_probability(base_cp)*(1-search_probability(base_cp)))**2
        def metrics(cp):
            return [float(((search_probability(cp[ix])-t)**2).mean()) for ix,t in target_sets]
        base_metrics=metrics(base_cp)
        trials=[]
        for shrink in (0,0.125,0.25,0.5,0.75,1.0):
            _,student=infer(setup(net,parent,rank,shrink,ones,zeros),ones)
            scales=np.ones(16)
            offsets=np.zeros(16)
            for b in range(16):
                local=bucket==b
                if local.sum()<100: continue
                w=weight[local]
                s,t=student[local],base_raw[local]
                s0,t0=np.average(s,weights=w),np.average(t,weights=w)
                v=np.average((s-s0)**2,weights=w)
                # A weak unit-slope prior prevents thin endgame bins from
                # changing slope because of a few exceptional positions.
                scales[b]=np.clip((np.average((s-s0)*(t-t0),weights=w)+100000)/(v+100000),0.85,1.15)
                offsets[b]=t0-scales[b]*s0
            params=setup(net,parent,rank,shrink,scales,offsets)
            _,raw=infer(params,scales)
            # Remove systematic offset left by rounding the newly scaled int8 weights.
            for b in range(16):
                local=bucket==b
                if local.sum()>=100:
                    offsets[b]+=np.average(base_raw[local]-raw[local],weights=weight[local])
            offsets=np.rint(offsets).astype("i4")
            cp,_=infer(setup(net,parent,rank,shrink,scales,offsets),scales)
            scores=metrics(cp)
            trials.append(dict(shrink=shrink,scale=scales.tolist(),offset=offsets.tolist(),
                               shallow_train_mse=scores[0],deep_train_mse=scores[1],
                               accepted=bool(all(t<=1.01*ref for t,ref in zip(scores,base_metrics)))))
        picked=max((r for r in trials if r["accepted"]),key=lambda r:r["shrink"])
        profile=dict(version=1,rank_sha256=hashlib.sha256(a.rank.read_bytes()).hexdigest(),
                     parent_sha256=hashlib.sha256(a.parent.read_bytes()).hexdigest(),trials=trials,picked=picked,
                     shallow_labels=hashlib.sha256(a.shallow.read_bytes()).hexdigest(),
                     deep_labels=hashlib.sha256(a.deep.read_bytes()).hexdigest(),
                     counts=[len(s[0]) for s in target_sets],base_mse=base_metrics,
                     criterion="largest rank update within 1% of parent probability MSE on both training teacher budgets")
        a.profile.write_text(json.dumps(profile,indent=2)+"\n")
    profile=json.loads(a.profile.read_text())
    if any(profile[k]!=hashlib.sha256(f.read_bytes()).hexdigest()
           for k,f in (("rank_sha256",a.rank),("parent_sha256",a.parent))):
        raise ValueError("Incompatible frozen rank networks")
    picked=profile["picked"]
    scales=np.asarray(picked["scale"])
    heads,bias,tails=setup(net,parent,rank,picked["shrink"],scales,picked["offset"])
    net.tails=tails
    net.psqt=np.rint(net.psqt*scales).astype("<i4")
    raw=net.materialize(dict(pairs=list(range(384)),threats=True,heads=heads,bias=bias))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_bytes(raw)
    print(picked["shrink"],picked["shallow_train_mse"],picked["deep_train_mse"],hashlib.sha256(raw).hexdigest())


if __name__=="__main__":
    main()
