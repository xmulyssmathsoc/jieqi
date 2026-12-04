"""Predict whether 16k- and 262k-node AB searches choose different moves."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from calibration.train import indexed_outcomes
from compute.features import features,unpack


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--count",type=int,default=2048)
    ap.add_argument("--out",type=Path,default=ROOT/"compute/allocation.json")
    a=ap.parse_args()
    shallow={r["i"]:r for r in map(json.loads,(ROOT/"model/distill/labels/teacher.jsonl").read_text().splitlines())}
    deep=(ROOT/"model/distill/deep-labels/teacher.jsonl").read_text().splitlines()[:a.count]
    if len(deep)!=a.count:raise ValueError("insufficient completed deep searches")
    groups=list(indexed_outcomes(ROOT/"research/data/jqe-formal"))
    xs,ys,train=[],[],[]
    for row in map(json.loads,deep):
        r=shallow[row["i"]]
        if row["fen"]!=r["fen"]:raise ValueError("position mismatch")
        fen=r["fen"].split()
        ply=2*(int(fen[4])-1)+(fen[1]=="b")
        xs.append(features(unpack(fen[0]),ply))
        ys.append(float(r["move"]!=row["move"]))
        train.append(groups[row["i"]][1])
    x=np.asarray(xs); y=np.array(ys); tr=np.array(train); avg=x[tr].mean(0); sd=x[tr].std(0)
    x=np.c_[np.ones(len(x)),(x-avg)/np.maximum(sd,1e-8)]
    def objective(w):
        logits=x[tr]@w
        err=expit(logits)-y[tr]
        return (np.logaddexp(0,logits).sum()-y[tr]@logits+4*(w[1:]@w[1:]),
                x[tr].T@err+8*np.r_[0,w[1:]])
    fit=minimize(objective,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B")
    if not fit.success:raise RuntimeError(fit.message)
    predictions=expit(x[~tr]@fit.x)
    p=float(y[tr].mean())
    out=dict(mean=avg.tolist(),std=sd.tolist(),weights=fit.x.tolist(),prior=p,
             train=int(tr.sum()),validation=int((~tr).sum()),
             brier=float(np.mean((predictions-y[~tr])**2)),constant_brier=float(np.mean((p-y[~tr])**2)),
             count=a.count,deep_prefix_sha256=hashlib.sha256(("\n".join(deep)+"\n").encode()).hexdigest())
    a.out.write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()
