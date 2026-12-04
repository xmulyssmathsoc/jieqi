#!/usr/bin/env python3
"""Choose a search horizon from predicted move instability with the same real clock."""
import json
import math
import subprocess
import sys
from pathlib import Path

from features import features, observe

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
MODEL=json.loads((HERE/"allocation.json").read_text())
HORIZON=json.loads((ROOT/"clock/time-policy.json").read_text())["options"]


def expected_horizon(position):
    board,ply=observe(position)
    x=features(board,ply)
    logit=MODEL["weights"][0]+sum(w*(v-m)/max(s,1e-8) for w,v,m,s in zip(MODEL["weights"][1:],x,MODEL["mean"],MODEL["std"]))
    instability=1/(1+math.exp(-max(-40,min(40,logit))))
    factor=max(.65,min(1.50,(instability/MODEL["prior"])**.75))
    horizon=max(HORIZON["TmMtgMin"],HORIZON["TmMtg"]-(ply//2)*HORIZON["TmMtgDec"]//10)
    return max(3,min(40,round(horizon/factor)))


def main():
    backend=ROOT/".cache/AB-JChess-20261127/abjchess-android-x86_64"
    position="position startpos"
    with subprocess.Popen([backend],cwd=backend.parent,text=True,stdin=subprocess.PIPE) as proc:
        for line in sys.stdin:
            if line.startswith("position "):
                position=line.strip()
            elif line.startswith("go ") and " wtime " in line and " movestogo " not in line:
                line=line.rstrip()+f" movestogo {expected_horizon(position)}\n"
            proc.stdin.write(line)
            proc.stdin.flush()
            if line.strip()=="quit":
                break
        proc.stdin.close()
        return proc.wait()


if __name__=="__main__":
    raise SystemExit(main())
