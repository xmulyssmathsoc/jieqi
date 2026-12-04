"""Replay all held-out expert choices through the trained native evaluator and measure exact ranking."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from rank_fit import DT, probabilities


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","original","fens","source","extractor","net","profile","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    train=np.load(a.data)["train"]
    orig=np.memmap(a.original,mode="r",dtype=DT)
    take=~train[orig["m"][:,0]]
    baseline=orig["m"][take]
    ids=set(np.unique(baseline[:,0]).tolist())
    cmd=[sys.executable,str(Path(__file__).with_name("rank_inputs.py")),str(a.source),str(a.fens)]
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
        fens=b"".join(line for line in proc.stdout if int(line.partition(b"\t")[0]) in ids)
        if proc.wait()!=0:
            raise RuntimeError("Failed to reconstruct held-out observer histories")
    move_rows=subprocess.run([a.extractor,a.net],input=fens,check=True,stdout=subprocess.PIPE).stdout
    actual=np.frombuffer(move_rows,dtype=DT)
    if not np.array_equal(baseline[:,[0,1,2,4,5,6,7]],actual["m"][:,[0,1,2,4,5,6,7]]):
        raise ValueError("Held-out legal move groups changed")
    if not np.array_equal(orig["x"][take],actual["x"]):
        raise ValueError("Frozen transformer altered during output training")
    profile=json.loads(a.profile.read_text())
    def evaluate(m):
        output=[0,0.,0]
        for spec in profile["by_stack"]:
            these=m[m[:,2]==spec["bucket"]]
            if not len(these): continue
            starts=np.r_[0,np.flatnonzero(np.diff(these[:,0]))+1]
            group=np.repeat(np.arange(len(starts)),np.diff(np.r_[starts,len(these)]))
            chosen=these[:,1].astype(bool)
            th=spec["theta"]
            pr=probabilities(-th[0]*these[:,3]/430+th[1]*these[:,6],starts,group)
            output[0]+=len(starts)
            output[1]-=float(np.log(np.maximum(pr[chosen],1e-24)).sum())
            output[2]+=int(np.sum(pr[chosen]>=np.maximum.reduceat(pr,starts)))
        n,loss,top=output
        return dict(positions=n,nll=loss/n,top1_including_ties=top/n)
    result=dict(native_legal_alternatives=len(actual),baseline=evaluate(baseline),candidate=evaluate(actual["m"]))
    a.out.write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
