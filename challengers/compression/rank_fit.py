"""Refit the scalar NNUE value by ranking an expert's quiet choices against same-board legal alternatives."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from refit_head import arrays, Hnn, packed

DT = np.dtype([("m","<i4",(8,)),("x","u1",(768,))])


def probabilities(scores, starts, group):
    z = np.exp(np.maximum(-60, scores - np.maximum.reduceat(scores, starts)[group]))
    return z / np.add.reduceat(z, starts)[group]


def hidden_outputs(x, b, net):
    h = x.astype("f4") @ net.heads[b].astype("f4").T + net.bias[b]
    h = h.astype("i4")
    c = np.clip(h[:, :15].astype("i8"), -32768, 32767)
    a = np.zeros((len(h),32),dtype="i4")
    a[:, :15] = np.minimum((c * c) >> 19,127)
    a[:, 15:30] = np.clip(h[:, :15] >> 6,0,127)
    bias,w,_,_ = arrays(net.tails[b])
    return np.clip((a @ w.astype("i4").T + bias) >> 6,0,127).astype("u1")


def fit_file(args, net):
    rec=np.memmap(args.choices, mode="r", dtype=DT)
    m=rec["m"].copy()
    with np.load(args.data) as d:
        train=d["train"][m[:,0]]
    inner=train & ((m[:,0]//512)%4==0)
    fit=train & ~inner
    all_params=[]
    stats=[]
    # Each quiet choice leaves the piece count and dark count unchanged, so all
    # alternatives of a board use the same material stack.
    for b in range(16):
        ids=np.flatnonzero(m[:,2]==b)
        if not len(ids):
            all_params.append(dict(bypass=[0]*768,final=[0]*32))
            continue
        local=m[ids]
        starts=np.r_[0, np.flatnonzero(np.diff(local[:,0]))+1]
        group=np.repeat(np.arange(len(starts)),np.diff(np.r_[starts,len(ids)]))
        gtrain=train[ids[starts]]
        gfit=fit[ids[starts]]
        ginner=inner[ids[starts]]
        chosen=local[:,1].astype(bool)
        if not np.all(np.add.reduceat(chosen.astype(int),starts)==1):
            raise ValueError("Each observed choice must be legal and unique")
        cp=-local[:,3].astype("f8")/430
        check=local[:,6].astype("f8")
        # Estimate searcher's temperature and check preference separately from
        # board values. An in-check afterstate has no quiescence stand-pat.
        def prob(theta, alternate=None):
            z=theta[0]*(cp if alternate is None else alternate)+theta[1]*check
            return probabilities(z,starts,group)
        def calib(gmask):
            def loss(theta):
                pr=prob(theta)
                val=-np.log(np.maximum(pr[chosen][gmask],1e-24)).sum()
                diff=(pr-chosen)*gmask[group]
                return val,np.asarray([diff@cp,diff@check])
            if gmask.sum()<20:
                return np.array([1.,0.])
            return minimize(loss,np.array([1.,0.]),jac=True,method="L-BFGS-B",bounds=((0.1,20),(-4,4))).x
        x=rec["x"][ids]
        last=hidden_outputs(x,b,net)
        px=(935+local[:,4]*93//5116)/1024*(218-np.minimum(local[:,5],120))/176/16
        # Values below are from the mover, while the native NNUE at the
        # child sees the opponent to move.
        j=np.column_stack((x.astype("f4")*(9600/8128),last.astype("f4")))
        j *= (-px/430).astype("f4")[:,None]
        del x,last
        def step(gmask, theta):
            if gmask.sum()<70:
                return np.zeros(800)
            pr=prob(theta)
            mask=gmask[group]
            grad=j[mask].T @ (chosen[mask].astype("f4")-pr[mask].astype("f4"))
            n=mask.sum()
            localj=j[mask]
            localp=pr[mask].astype("f4")
            gstarts=np.r_[0,np.flatnonzero(np.diff(local[mask,0]))+1]
            glabel=np.repeat(np.arange(len(gstarts)),np.diff(np.r_[gstarts,n]))
            mean=np.add.reduceat(localj*localp[:,None],gstarts,axis=0)
            centered=localj-mean[glabel]
            centered*=np.sqrt(localp)[:,None]
            gram=centered.T @ centered
            theta0=float(theta[0])
            gram*=theta0**2
            # Weights and final units are bounded even when highly correlated.
            gram.flat[::len(gram)+1] += 0.12*(1+900/gmask.sum())
            return np.linalg.solve(gram,theta0*grad)
        q0=np.r_[net.heads[b,15].astype("i4"),net.tails[b][1156:].view("i1").astype("i4")]
        def quantized(delta,shrink):
            return np.clip(np.rint(q0+shrink*delta),-128,127).astype("i4")-q0
        theta=calib(gfit)
        s=step(gfit,theta)
        gains=[]
        for shr in (0,0.125,0.25,0.5,1.0):
            q=quantized(s,shr)
            pp=prob(theta,cp+j @ q.astype("f4"))
            gains.append(float(-np.log(np.maximum(pp[chosen][ginner],1e-24)).sum()))
        # Shrinkage is selected globally below; save its final and inner values.
        theta=calib(gtrain)
        final=step(gtrain,theta)
        original=prob(theta)
        by_shrink=[]
        for shrink in (0,0.125,0.25,0.5,1.0):
            q=quantized(final,shrink)
            pr=prob(theta,cp+j @ q.astype("f4"))
            by_shrink.append(dict(q=q.tolist(),valid_nll=float(-np.log(np.maximum(pr[chosen][~gtrain],1e-24)).sum()),
                                  valid_top=int(np.sum((pr[chosen]>=np.maximum.reduceat(pr,starts))[~gtrain]))))
        all_params.append(by_shrink)
        stats.append(dict(bucket=b, groups=len(starts), choices=len(ids), train_groups=int(gtrain.sum()),
                          inner_groups=int(ginner.sum()), valid_groups=int((~gtrain).sum()),
                          inner_nll=gains, theta=theta.tolist(),
                          baseline_valid_nll=float(-np.log(np.maximum(original[chosen][~gtrain],1e-24)).sum())))
    grid=[0,0.125,0.25,0.5,1.0]
    total_inner=np.asarray([s["inner_nll"] for s in stats]).sum(0)
    picked=int(total_inner.argmin())
    train=sum(s["train_groups"] for s in stats)
    valid=sum(s["valid_groups"] for s in stats)
    base_nll=sum(s["baseline_valid_nll"] for s in stats)/valid
    test_nll=sum(b[picked]["valid_nll"] for b in all_params if isinstance(b,list))/valid
    top0=sum(b[0]["valid_top"] for b in all_params if isinstance(b,list))/valid
    top=sum(b[picked]["valid_top"] for b in all_params if isinstance(b,list))/valid
    weights=[b[picked]["q"] if isinstance(b,list) else [0]*800 for b in all_params]
    return dict(parent_sha256=hashlib.sha256(args.parent.read_bytes()).hexdigest(),train_groups=train,
                valid_groups=valid, choices=len(rec), shrink=grid[picked], source="within-board expert quiet-move ranks",
                inner_grid_nll=total_inner.tolist(),baseline_validation_nll=base_nll,validation_nll=test_nll,
                baseline_top1=top0,validation_top1=top,weights=weights,by_stack=stats)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("teacher","parent","profile","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--choices",type=Path)
    p.add_argument("--data",type=Path)
    args=p.parse_args()
    net=Hnn(args.teacher)
    parent=json.loads(args.parent.read_text())
    net.tails=[np.frombuffer(bytes.fromhex(row),dtype="u1") for row in parent["heads_hex"]]
    if args.choices:
        profile=fit_file(args,net)
        args.profile.write_text(json.dumps(profile,separators=(",",":"))+"\n")
    else:
        profile=json.loads(args.profile.read_text())
    if profile["parent_sha256"] != hashlib.sha256(args.parent.read_bytes()).hexdigest():
        raise ValueError("Wrong parent head")
    heads=net.heads.astype("i4")
    for b,q in enumerate(np.asarray(profile["weights"])):
        heads[b,15]+=q[:768]
        bias,w,fb,fw=arrays(net.tails[b])
        new=fw.astype("i4")+q[768:]
        if new.min() < -128 or new.max() > 127:
            raise ValueError("Final weight outside int8 range")
        net.tails[b]=packed(bias,w,fb,new)
    result=net.materialize({"pairs":list(range(384)),"threats":True,"heads":heads})
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_bytes(result)
    print(profile["train_groups"],profile["valid_groups"],profile["shrink"],profile["baseline_validation_nll"],
          profile["validation_nll"],profile["baseline_top1"],profile["validation_top1"],hashlib.sha256(result).hexdigest())


if __name__=="__main__":
    main()
