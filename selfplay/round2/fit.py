"""Fit baseline-preserving bypass corrections and an otherwise identical unanchored ablation."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from selfplay.network import arrays, materialize, sha
from selfplay.records import games
from selfplay.train import examples, extract, fen, loss
from selfplay.round2.probe import eligible

SCALE = 400.0


def probe_logit(label):
    if label["type"] == "mate":
        return 25.0 * np.sign(label["score"])
    return label["score"] / SCALE


def dataset(shards, probes):
    fens, rows = [], []
    source, seen = [], set()
    for directory in sorted(shards.glob("shard-*")):
        source_bytes = (directory / "observations.bin.gz").read_bytes()
        meta = json.loads((directory / "games.json").read_text())
        probe_bytes = (probes / (directory.name + ".json")).read_bytes()
        annotations = json.loads(probe_bytes)
        if sha(source_bytes) != meta["compressed_sha256"] or annotations["input_sha256"] != sha(source_bytes):
            raise ValueError("shard checksum mismatch")
        labels = {(x["deal"],x["ply"]):x for x in annotations["positions"]}
        source.append({"shard":directory.name, "records":sha(source_bytes), "labels":sha(probe_bytes)})
        for idx, game in zip(meta["games"], games(gzip.decompress(source_bytes)), strict=True):
            deal = idx["deal"]
            if deal in seen:
                raise ValueError("duplicate training deal")
            seen.add(deal)
            for ply, observation in enumerate(game):
                if not eligible(ply, observation):
                    continue
                pos = fen(observation)
                fens.append(pos)
                score = float(expit(observation[14]/SCALE))
                final = (observation[15]+1)/2
                future = [expit(game[ply+j][14] / SCALE) if ply+j < len(game) else final for j in (2,6)]
                annotation = labels.pop((deal,ply), None)
                shallow = deep = np.nan
                if annotation:
                    if (annotation["fen"] != pos or annotation["partition"] != idx["partition"]
                            or annotation["game_search_cp"] != observation[14]):
                        raise ValueError("probe has incorrect perspective, label or split")
                    shallow, deep = [expit(probe_logit(a)) for a in annotation["labels"]]
                boot = 0.3*score + 0.7*deep if annotation else score
                target = 0.6*boot + 0.15*(future[0]+future[1]) + 0.10*final
                rows.append((idx["partition"]=="train",target,final,score,
                             abs(future[0]-future[1]),shallow,deep))
        if labels:
            raise ValueError("unconsumed probe label")
    return fens,np.asarray(rows),source,seen


def optimize(x, logits, target, w, anchor):
    """Penalize drift on accurate, stable original estimates with extra soft baseline labels."""
    center=(x*w[:,None]).sum(axis=0)/w.sum()
    design=x-center
    prior=expit(logits)
    mass=w+anchor
    weighted=w*target+anchor*prior
    d=design.shape[1]
    def objective(theta):
        logit=logits+design@theta[:d]+theta[-1]
        grad=mass*expit(logit)-weighted
        value=mass@np.logaddexp(0,logit)-weighted@logit
        value+=0.13*np.dot(theta[:d],theta[:d])+150*theta[-1]**2
        gradient=np.r_[design.T@grad+0.26*theta[:d], grad.sum()+300*theta[-1]]
        return value,gradient
    fit=minimize(objective,np.zeros(d+1),jac=True,method="L-BFGS-B",
                 options={"maxiter":900,"ftol":1e-11})
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x[:-1],fit.x[-1]


def update(parent, data, rows, reliable, use_anchor):
    buckets=data["meta"][:,0]
    base=data["meta"][:,1]/SCALE
    m=data["meta"]
    factor=(9600/8128/16)*(935+m[:,4]*93//5116)/1024*(218-np.minimum(m[:,5],120))/176
    x=data["x"].astype(float)*(factor[:,None]/SCALE)
    train=rows[:,0].astype(bool)
    sample_weight=np.where(np.isfinite(rows[:,6]),4.0,1.0)
    anchor=sample_weight*(0.15+3.0*reliable) if use_anchor else np.zeros(len(rows))
    readouts=list(arrays(parent))
    model={"schema":1,"parent_sha256":sha(parent),"rows":[],"bias":[]}
    for phase in (0,1):
        mask=train&(buckets//8==phase)
        slope,intercept=optimize(x[mask],base[mask],rows[mask,1],sample_weight[mask],anchor[mask])
        for bucket in range(phase*8,phase*8+8):
            old_bias,mat=readouts[bucket]
            old=mat[:,15,:].reshape(-1).astype(int)
            new=np.clip(old+np.rint(0.7*np.clip(slope,-22,22)).astype(int),-128,127)
            local=train&(buckets==bucket)
            if np.count_nonzero(local)<48:
                local=mask
            weights=sample_weight[local]
            mean=np.average(x[local],axis=0,weights=weights)
            adjustment=(0.7*intercept - mean@(new-old))*SCALE/np.average(factor[local],weights=weights)
            model["rows"].append(new.tolist())
            model["bias"].append(int(old_bias[15])+round(float(adjustment)))
    return model


def metrics(mask, label, result, old, new):
    return {"positions":int(mask.sum()),"parent_target_ce":loss(label[mask],old[mask]),
            "student_target_ce":loss(label[mask],new[mask]),
            "parent_outcome_ce":loss(result[mask],old[mask]),"student_outcome_ce":loss(result[mask],new[mask]),
            "mean_abs_delta_cp":float(np.mean(np.abs(new[mask]-old[mask])))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("shards","probes","parent","extractor","out","net-out","control"):
        p.add_argument("--"+field,type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    fens,rows,sources,deals=dataset(a.shards,a.probes)
    data=extract(a.extractor,a.parent,fens)
    parent=a.parent.read_bytes()
    if sha(parent)!=json.loads((a.shards/"config.json").read_text())["net_sha256"]:
        raise ValueError("expected generating parent")
    old=data["meta"][:,1].astype(float)
    prior=expit(old/SCALE)
    probed=np.isfinite(rows[:,6])
    # For a probed position the two independent depths must agree too.
    reliable=(np.abs(prior-rows[:,3])<=0.035)&(rows[:,4]<=0.10)&(~probed|(np.abs(rows[:,6]-rows[:,5])<=0.06))
    test=~rows[:,0].astype(bool)
    diagnostics={}
    with tempfile.TemporaryDirectory() as temp:
        for mode,use_anchor in (("unanchored",False),("anchored",True)):
            net_path=a.net_out if use_anchor else Path(temp)/"ablation.nnue"
            model=update(parent,data,rows,reliable,use_anchor)
            model["network_sha256"]=materialize(a.parent,model,net_path)
            (a.out/(mode+"-head.json")).write_text(json.dumps(model,separators=(",",":"))+"\n")
            new=extract(a.extractor,net_path,fens)["meta"][:,1]
            evaluated={}
            for name, subset in (("validation",test),("original_accurate_stable",test&reliable),
                                 ("other_validation",test&~reliable),("training",~test)):
                if subset.any():
                    evaluated[name]=metrics(subset,rows[:,1],rows[:,2],old,new)
            mask=test&probed
            evaluated["validation_depth_probes"]={
                "positions":int(mask.sum()),"absolute_depth_probability_shift":float(np.mean(np.abs(rows[mask,6]-rows[mask,5]))),
                "parent_ce_to_131072":loss(rows[mask,6],old[mask]),
                "student_ce_to_131072":loss(rows[mask,6],new[mask])}
            diagnostics[mode]=evaluated
    # Earlier round is used only as a separate frozen distribution check, never for fitting.
    known=set()
    for meta in sorted(a.control.glob("shard-*/games.json")):
        known.update(r["deal"] for r in json.loads(meta.read_text())["games"])
    if known & deals:
        raise ValueError("duplicate deal across rounds")
    ctrl_digest=json.loads((a.control/"config.json").read_text())["net_sha256"]
    cfen,yt,wdl,tr,counts,_=examples([a.control],ctrl_digest)
    held=np.flatnonzero(~tr)
    cf=[cfen[i] for i in held]
    scores=[extract(a.extractor,net,cf)["meta"][:,1] for net in (a.parent,a.net_out)]
    diagnostics["round1_control"]=metrics(np.ones(len(held),bool),yt[held],wdl[held],*scores)
    report={"schema":1,"parent_sha256":sha(parent),"extractor_sha256":sha(a.extractor.read_bytes()),
            "deals":len(deals),"probes":int(probed.sum()),"round1_deals_excluded":len(known),
            "datasets":sources,"metrics":diagnostics}
    (a.out/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(diagnostics,indent=2),flush=True)


if __name__=="__main__":
    main()
