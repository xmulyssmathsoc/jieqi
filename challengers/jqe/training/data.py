"""Build deal-disjoint JQE examples from public expert, November search and fresh selfplay records."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.special import expit

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from selfplay.records import games
from selfplay.train import fen


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fold(seed,validation):
    return 2 if validation else int(hashlib.sha256(f"jqe-inner-v1/{seed}".encode()).digest()[0]<42)


def build(out):
    out.mkdir(parents=True,exist_ok=True)
    with gzip.open(ROOT/"research/data/teacher-inputs.fen.gz","rt") as f:
        fens=f.read().splitlines()
    public=[]
    sources={}
    for f in sorted((ROOT/"research/data/jqe-formal").glob("*/games.jsonl.gz")):
        sources[str(f.relative_to(ROOT))]=digest(f)
        for line in gzip.open(f,"rt"):
            g=json.loads(line)
            for ply in range(len(g["moves"])):
                if ply>=4 and (ply+g["pair"])%3==0:
                    public.append(fold(g["seed"],int(g["seed"])%5==0))
    if len(public)!=len(fens):
        raise ValueError("Feature ordering differs from public traces")
    public=np.asarray(public,dtype="u1")
    subsets={}
    for key,file in (("deep",ROOT/"model/distill/deep-labels/teacher.jsonl"),
                     ("short",ROOT/"model/distill/labels/teacher.jsonl"),
                     ("expert",ROOT/"challengers/compression/expert-targets.jsonl.gz")):
        with (gzip.open(file,"rt") if file.suffix==".gz" else file.open()) as source:
            rows=[json.loads(l) for l in source]
        ids=np.asarray([r["i"] for r in rows],dtype="i4")
        if any("fen" in r and r["fen"]!=fens[r["i"]] for r in rows):
            raise ValueError("Search label FEN mismatch")
        y=expit(np.asarray([r["score"] if r["type"]=="cp" else 32000*np.sign(r["score"]) for r in rows])/430)
        subsets[key]=np.rec.fromarrays([ids,y.astype("f4"),public[ids]],names="i,y,fold")
        sources[str(file.relative_to(ROOT))]=digest(file)
    ids,ys,split=[],[],[]
    deals=set()
    for folder in sorted((ROOT/"selfplay/round1/shards").glob("shard-*")):
        desc=folder/"games.json"
        payload=folder/"observations.bin.gz"
        info=json.loads(desc.read_text())
        if digest(payload)!=info["compressed_sha256"]:
            raise ValueError("Selfplay digest mismatch")
        sources[str(payload.relative_to(ROOT))]=digest(payload)
        for header,game in zip(info["games"],games(gzip.decompress(payload.read_bytes())),strict=True):
            deal=header["deal"]
            if deal in deals: raise ValueError("Duplicate selfplay deal")
            deals.add(deal)
            f=fold(deal,header["partition"]=="validation")
            for k,row in enumerate(game):
                if k<4 or (k+header["index"])%2: continue
                ids.append(len(fens))
                fens.append(fen(row))
                # Use both the actual move-search value and game outcome, adapting
                # to fresh deals from the released AB family without sharing private observations.
                ys.append(0.82*expit(row[14]/430)+0.18*(row[15]+1)/2)
                split.append(f)
    subsets["selfplay"]=np.rec.fromarrays([np.asarray(ids,"i4"),np.asarray(ys,"f4"),np.asarray(split,"u1")],names="i,y,fold")
    np.savez_compressed(out/"targets.npz",**subsets)
    fen_text=("\n".join(fens)+"\n").encode()
    with (out/"fens.txt.gz").open("wb") as raw,gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0) as z:
        z.write(fen_text)
    return dict(fens=len(fens),fen_sha256=hashlib.sha256(fen_text).hexdigest(),selfplay_deals=len(deals),sources=sources,
                counts={k:dict(Counter(str(int(f)) for f in v["fold"])) for k,v in subsets.items()},
                fold_labels={"0":"fit","1":"inner selection","2":"held game seeds"})


def extract(exe,net,fens):
    p=subprocess.run([exe,net],input=fens,stdout=subprocess.PIPE,check=True)
    if len(p.stdout)%72: raise ValueError("Bad trace size")
    return np.frombuffer(p.stdout,dtype="<f4").reshape(-1,18)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("extractor",type=Path)
    p.add_argument("upstream",type=Path)
    p.add_argument("report",type=Path)
    a=p.parse_args()
    report=build(a.work)
    fens=gzip.open(a.work/"fens.txt.gz","rb").read()
    nets=a.upstream/"engine/nets"
    for key,net in (("it014",nets/"it014.jqn"),("xpl",nets/"xpl-xpl1-r5/last.jqn")):
        d=extract(a.extractor,net,fens)
        if len(d)!=report["fens"]: raise ValueError("Missing native observations")
        target=a.work/(key+".npy")
        np.save(target,d)
        report[key]=dict(net_sha256=digest(net),trace_sha256=digest(target),shape=list(d.shape))
    a.report.write_text(json.dumps(report,indent=2)+"\n")
    print(report["fens"],report["counts"])
