"""Counterfactual AB searches. The predictor receives no true label or deal identifier."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import re

from extract import KINDS, OUT, ROOT

EXE = ROOT/".cache/AB-JChess-20261127/abjchess-android-x86_64"
NET = EXE.with_name("abjchess-20261127.nnue")


class Oracle:
    def __init__(self):
        self.p=subprocess.Popen([str(EXE)], cwd=EXE.parent, stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True, bufsize=1)
        self.send("uci")
        self.read("uciok")
        self.send("setoption name Threads value 1")
        self.send("setoption name Hash value 2")
        self.send("setoption name EvalFile value "+str(NET))
        self.send("isready")
        self.read("readyok")

    def send(self,x):
        self.p.stdin.write(x+"\n")
        self.p.stdin.flush()

    def read(self,token):
        info = None
        for raw in self.p.stdout:
            line=raw.strip()
            if line.startswith(("info string bad","info string ERROR","info string invalid","info string EvalFile load failed")):
                raise RuntimeError(line)
            if line.startswith("info depth"):
                info = line
            if line == token or line.startswith(token+" "):
                return line,info
        raise RuntimeError("engine quit")

    def score(self,prefix,move=None):
        self.send("ucinewgame")
        self.send("position startpos moves "+" ".join(prefix))
        self.send("go nodes 2048" + (" searchmoves "+move if move else ""))
        best,info=self.read("bestmove")
        if info is None:
            raise ValueError(best)
        v=re.search(r"score (cp|mate) (-?\d+)",info)
        value=int(v[2])
        if v[1]=="mate":
            value = 3000 if value>0 else -3000
        return {"move":best.split()[1],"cp":max(-3000,min(3000,value)),"depth":int(info.split()[2])}


def predict_features(engine,visible,actor,capture,action,urn):
    features = {}
    for i,k in enumerate(KINDS):
        if urn[i]==0:
            continue
        replay = list(visible)
        replay[capture] += k.lower() if actor==0 else k
        best=engine.score(replay)
        forced=engine.score(replay,action)
        if forced["move"] != action:
            raise ValueError("forced search did not search the observed action")
        features[k] = {"best":best, "observed":forced}
    return features


if __name__=="__main__":
    engine=Oracle()
    path=OUT/"counterfactuals.jsonl"
    done={r["id"] for r in map(json.loads,path.read_text().splitlines())} if path.exists() else set()
    try:
        with path.open("a") as f:
            for line in (OUT/"events.jsonl").read_text().splitlines():
                r=json.loads(line)
                if r["id"] in done: continue
                x=predict_features(engine,r["visible"],r["color"],r["first_capture"],r["action"],r["urn"])
                f.write(json.dumps({"id":r["id"],"alternatives":x},separators=(",",":"))+"\n")
                f.flush()
                if (r['id']+1)%100==0: print(r['id']+1,flush=True)
    finally:
        engine.send("quit")
        engine.p.wait()
