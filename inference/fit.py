"""Conditional log-likelihood for the hidden identity with the physical urn as an offset."""
import hashlib
import json
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from extract import KINDS, OUT


def read_data():
    events = [json.loads(l) for l in (OUT/"events.jsonl").read_text().splitlines()]
    estimates = {j["id"]:j["alternatives"] for j in map(json.loads,(OUT/"counterfactuals.jsonl").read_text().splitlines())}
    if len(estimates) != len(events):
        raise ValueError("incomplete counterfactuals")
    priors, action, control, target, train, groups = [], [], [], [], [], []
    for e in events:
        n = np.asarray(e["urn"], dtype=float)
        with np.errstate(divide="ignore"):
            priors.append(np.log(n/n.sum()))
        acts, controls = [], []
        for k in KINDS:
            if k not in estimates[e["id"]]:
                acts.append([0.,0.]); controls.append([0.]); continue
            info = estimates[e["id"]][k]
            best, observed = info["best"], info["observed"]
            acts.append([float(best["move"] == e["action"]), float(np.clip((observed["cp"]-best["cp"])/100.,-8,2))])
            controls.append([float(np.clip(best["cp"]/430.,-5,5))])
        action.append(acts)
        control.append(controls)
        target.append(KINDS.index(e["label"]))
        train.append(e["split"]=="train")
        groups.append(e["seed"])
    return tuple(np.asarray(x) for x in (priors, action, control, target, train, groups))


def nll(x, prior, feat, target):
    scores = prior + feat @ x
    return logsumexp(scores, axis=1) - scores[np.arange(len(scores)),target]


def fit(prior, features, y, bounded):
    def objective(w):
        return nll(w,prior,features,y).mean() + 0.002*(w@w)
    opt = minimize(objective, np.zeros(features.shape[-1]),method="L-BFGS-B",
                   bounds=([(0,4)] if bounded else [(-4,4)])*features.shape[-1])
    if not opt.success: raise ValueError(opt.message)
    return opt.x


def interval(delta, groups):
    kinds,ids = np.unique(groups,return_inverse=True)
    sums = np.bincount(ids,weights=delta)
    counts = np.bincount(ids)
    rng = np.random.default_rng(907417)
    bs = rng.integers(0,len(kinds),(10000,len(kinds)))
    means = sums[bs].sum(axis=1) / counts[bs].sum(axis=1)
    return list(map(float,np.quantile(means,[.025,.975])))


def main():
    prior, action, control, targets, train, deals = read_data()
    valid=~train
    if set(deals[train]) & set(deals[valid]): raise ValueError("split leaked")
    base = -prior[np.arange(len(targets)), targets]
    report=dict(loss="natural-log loss (nats per true identity)", train_deals=len(set(deals[train])),
                test_deals=len(set(deals[valid])), train_events=int(train.sum()),test_events=int(valid.sum()),
                train_urn_loss=float(base[train].mean()),test_urn_loss=float(base[valid].mean()),profiles={})
    for name,feature,bounds in [("action_likelihood",action,True),("unconditioned_score_control",control,False)]:
        w=fit(prior[train],feature[train],targets[train],bounds)
        losses=nll(w,prior,feature,targets)
        gain=base-losses
        report["profiles"][name]={"coefficients":w.tolist(),"train_loss":float(losses[train].mean()),
                                 "test_loss":float(losses[valid].mean()),"test_gain":float(gain[valid].mean()),
                                 "test_paired_deal_bootstrap95":interval(gain[valid],deals[valid]),
                                 "test_top1":float(((prior+feature@w).argmax(axis=1)[valid]==targets[valid]).mean())}
    report["test_prior_top1"]=float((prior[valid].argmax(axis=1)==targets[valid]).mean())
    print(json.dumps(report,indent=2))
    (OUT/"result.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
