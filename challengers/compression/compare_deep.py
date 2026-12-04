"""Measure frozen models on unseen public games labeled by the 262k-node November teacher."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess

import numpy as np

from mix_threats import search_probability


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("labels",type=Path)
    p.add_argument("extractor",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("nets",type=Path,nargs="+")
    a=p.parse_args()
    mask=np.load(a.data)["train"]
    rows=[json.loads(l) for l in a.labels.read_text().splitlines()]
    rows=[r for r in rows if not mask[r["i"]]]
    targets=np.array([r["score"] if r["type"]=="cp" else 32000*np.sign(r["score"]) for r in rows])
    fens=("\n".join(r["fen"] for r in rows)+"\n").encode()
    report=dict(validation_positions=len(rows), labels_sha256=hashlib.sha256(a.labels.read_bytes()).hexdigest(), models=[])
    for model in a.nets:
        raw=model.read_bytes()
        width=struct.unpack_from("<I",raw,12)[0]
        result=subprocess.run([a.extractor,model],input=fens,check=True,stdout=subprocess.PIPE)
        records=np.frombuffer(result.stdout,dtype=[("meta","<i4",(6,)),("x","u1",(width,))])
        prediction=records["meta"][:,1]
        err=search_probability(prediction)-search_probability(targets)
        report["models"].append(dict(model=model.name,sha256=hashlib.sha256(raw).hexdigest(),width=width,
                                     score_mse=float((err**2).mean()), mean_probability_error=float(err.mean())))
    a.out.write_text(json.dumps(report,indent=2)+"\n")
    print([(m["model"],round(m["score_mse"],6)) for m in report["models"]])


if __name__=="__main__":
    main()
