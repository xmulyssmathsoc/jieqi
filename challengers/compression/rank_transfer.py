"""Check a frozen quiet-move ranking model against best moves from an independent deep teacher."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from rank_fit import DT, probabilities


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","labels","extractor","profile","out"):
        p.add_argument(k,type=Path)
    p.add_argument("net",type=Path,nargs="+")
    a=p.parse_args()
    train=np.load(a.data)["train"]
    rows=[json.loads(s) for s in a.labels.read_text().splitlines()]
    rows=[r for r in rows if not train[r["i"]]]
    fens="".join(f"{r['i']}\t{r['move']}\t{r['fen']}\n" for r in rows).encode()
    theta={r["bucket"]:r["theta"] for r in json.loads(a.profile.read_text())["by_stack"]}
    result=dict(held_public_positions=len(rows),teacher_sha256=hashlib.sha256(a.labels.read_bytes()).hexdigest(),
                condition="Deep teacher played a revealed quiet move with at least one other legal revealed quiet",
                networks=[])
    for net in a.net:
        with net.open("rb") as f:
            width=int.from_bytes(f.read(16)[12:16],"little")
        if width!=768:
            raise ValueError("Extractor for this test requires a width of 768")
        buf=subprocess.run([a.extractor,net],input=fens,stdout=subprocess.PIPE,check=True).stdout
        m=np.frombuffer(buf,dtype=DT)["m"]
        loss=top=n=0
        for b in np.unique(m[:,2]):
            local=m[m[:,2]==b]
            starts=np.r_[0,np.flatnonzero(np.diff(local[:,0]))+1]
            group=np.repeat(np.arange(len(starts)),np.diff(np.r_[starts,len(local)]))
            z=-local[:,3]*theta[b][0]/430+theta[b][1]*local[:,6]
            prob=probabilities(z,starts,group)
            chosen=local[:,1].astype(bool)
            loss-=np.log(prob[chosen]).sum()
            top+=(prob[chosen]>=np.maximum.reduceat(prob,starts)).sum()
            n+=len(starts)
        result["networks"].append(dict(name=net.name,sha256=hashlib.sha256(net.read_bytes()).hexdigest(),
                                       positions=n,legal_alternatives=len(m),nll=float(loss/n),top1=float(top/n)))
    a.out.write_text(json.dumps(result,indent=2)+"\n")
    print([(r["name"],r["positions"],round(r["nll"],4),round(r["top1"],4)) for r in result["networks"]])


if __name__=="__main__":
    main()
