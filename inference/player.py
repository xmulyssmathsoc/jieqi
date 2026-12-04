"""Budgeted opponent-action inference, using the same thread and hash table as ordinary search."""
import math
from pathlib import Path
import json
import subprocess
import sys
import time

from extract import DARK, KINDS, COUNTS, OUT, ROOT

EXEC = ROOT/".cache/action-belief/bin/abjchess-x86-64-avx512icl"
COEFS = json.loads((OUT/"result.json").read_text())["profiles"]["action_likelihood"]["coefficients"]


def state(tokens):
    observer = len(tokens) % 2
    dark, public, counts = DARK.copy(), [], list(COUNTS)
    first = None
    for i, tok in enumerate(tokens):
        actor = i % 2
        src, dst = tok[:2], tok[2:4]
        revealed = src in dark
        if actor != observer and dst in dark:
            if first is not None:
                return None
            first = i
        if actor == observer and revealed:
            counts[KINDS.index(tok[4].upper())] -= 1
        # Opponent did not observe our private captures. Only public prefixes may reach the model.
        public.append(tok[:4+int(revealed)])
        dark.discard(src)
        dark.discard(dst)
    if first is None or len(public) < first + 3 or sum(counts) <= 1:
        return None
    return tuple(public[:first+2]), first, public[first+2][:4], observer, counts


class Player:
    def __init__(self):
        self.p = subprocess.Popen([str(EXEC)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                  cwd=EXEC.parent,bufsize=1)
        self.position = "position startpos"
        self.cache = {}

    def send(self,s):
        self.p.stdin.write(s+"\n")
        self.p.stdin.flush()

    def drain(self,end,forward=False):
        info = []
        for line in self.p.stdout:
            line=line.strip()
            if forward: print(line,flush=True)
            if line.startswith(("info string bad","info string ERROR","info string invalid")):
                raise ValueError(line)
            if line.startswith("info depth"): info=line.split()
            if line.split(maxsplit=1)[:1] == [end]:
                return line,info
        raise RuntimeError("engine terminated")

    def probe(self, prefix, action, kind, capturer, index):
        hist=list(prefix)
        hist[index]+=kind.upper() if capturer==1 else kind.lower()
        values=[]
        best=None
        for force in (False,True):
            self.send("ucinewgame")
            self.send("position startpos moves "+" ".join(hist))
            self.send("go nodes 2048 movetime 4" + (" searchmoves "+action if force else ""))
            line,info=self.drain("bestmove")
            if not info: return 1.0
            if not force: best=line.split()[1]
            j=info.index("score"); v=int(info[j+2])
            if info[j+1]=="mate": v=3000 if v>0 else -3000
            values.append(max(-3000,min(3000,v)))
        regret=max(-8.,min(2.,(values[1]-values[0])/100.))
        return math.exp(COEFS[0]*float(best==action)+COEFS[1]*regret)

    def weights(self, tokens, deadline):
        obs=state(tokens)
        if not obs: return None
        prefix, index, action, observer, counts=obs
        cache=self.cache.setdefault((prefix,action),{})
        candidates=[k for i,k in enumerate(KINDS) if counts[i]]
        for k in candidates:
            if k not in cache:
                if time.perf_counter()+.008 >= deadline: break
                cache[k]=self.probe(prefix,action,k,1-observer,index)
        if not all(k in cache for k in candidates): return None
        norm=sum(n*cache.get(k,0) for n,k in zip(counts,KINDS))
        return [max(1,round(1024*(n-n*cache[k]/norm))) if n else 0 for n,k in zip(counts,KINDS)]

    def main(self):
        zeros="beliefweights 0 0 0 0 0 0"
        for line in sys.stdin:
            s=line.strip()
            if not s: continue
            cmd=s.split()[0]
            if cmd in ("uci","isready"):
                self.send(s)
                self.drain("uciok" if cmd=="uci" else "readyok",True)
            elif cmd=="ucinewgame":
                self.cache.clear()
                self.send(zeros)
                self.send(s)
            elif cmd=="position":
                self.position=s
            elif cmd=="go":
                start=time.perf_counter()
                self.send(zeros)
                base,sep,moves=self.position.partition(" moves ")
                words=s.split()
                if "movetime" in words and base=="position startpos":
                    i=words.index("movetime")+1; budget=int(words[i])
                    w=self.weights(moves.split(),start+budget*.00048)
                    if w:
                        self.send("beliefweights "+" ".join(map(str,w)))
                        print("info string inferred root weights "+" ".join(map(str,w)),flush=True)
                    words[i]=str(max(1,budget-math.ceil((time.perf_counter()-start)*1000)))
                self.send(self.position)
                self.send(" ".join(words))
                self.drain("bestmove",True)
            elif cmd=="quit":
                self.send(s)
                break
            else:
                self.send(s)
        self.p.stdin.close()
        self.p.wait()


if __name__=="__main__":
    Player().main()
