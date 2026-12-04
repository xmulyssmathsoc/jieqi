"""Extract the JQE native integer input activations and November teacher static targets."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from data import ROOT, fold


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("teacher_data",type=Path)
    p.add_argument("base",type=Path)
    p.add_argument("extractor",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    fens=gzip.open(a.work/"fens.txt.gz","rb").read()
    z=subprocess.run([a.extractor,a.base,"--inputs"],input=fens,stdout=subprocess.PIPE,check=True).stdout
    inputs=np.frombuffer(z,dtype="u1").reshape(-1,512)
    np.save(a.work/"it014-inputs.npy",inputs)
    folds=[]
    for file in sorted((ROOT/"research/data/jqe-formal").glob("*/games.jsonl.gz")):
        for row in gzip.open(file,"rt"):
            g=json.loads(row)
            for ply in range(len(g["moves"])):
                if ply>=4 and (ply+g["pair"])%3==0:
                    folds.append(fold(g["seed"],int(g["seed"])%5==0))
    with np.load(a.teacher_data) as d:
        y=d["meta"][:,1].astype("<i2")
        f=np.asarray(folds,dtype="u1")
        if not np.array_equal(f<2,d["train"]):
            raise ValueError("Static teacher split mismatch")
    a.out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(a.out/"dense-teacher.npz",cp=y,fold=f)
    print(inputs.shape,len(f),hashlib.sha256(z).hexdigest())


if __name__=="__main__":
    main()
