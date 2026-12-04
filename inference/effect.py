"""Quantify the implied change to the next surviving dark piece's distribution."""
import json
import numpy as np
from scipy.special import softmax
from fit import read_data
from extract import OUT


def main():
    result=json.loads((OUT/"result.json").read_text())
    weights=result["profiles"]["action_likelihood"]["coefficients"]
    logprior,X,_,labels,train,_=read_data()
    urn=np.array([e["urn"] for e in map(json.loads,(OUT/"events.jsonl").read_text().splitlines())])
    p=np.exp(logprior)
    q=softmax(logprior+X@np.array(weights),axis=1)
    # With one unobserved removal, each remaining live square is exchangeable.
    alive=(urn-q)/(urn.sum(axis=1)[:,None]-1)
    loss_tv=np.abs(q-p).sum(axis=1)/2
    reveal_tv=np.abs(alive-p).sum(axis=1)/2
    out={"sample":"previously separated held-out events","hidden_identity_mean_TV":float(loss_tv[~train].mean()),
         "next_live_reveal_mean_TV":float(reveal_tv[~train].mean()),
         "next_live_reveal_p90_TV":float(np.quantile(reveal_tv[~train],.90)),
         "next_live_reveal_max_TV":float(reveal_tv[~train].max()),
         "scope":"implied one-loss model for the original capture; calculations ignore second capture on the response"}
    print(json.dumps(out,indent=2))


if __name__=="__main__": main()
