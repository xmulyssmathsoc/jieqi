"""Replay the active public history and capture the native UCI outputs at a fixed total budget."""
import json
import subprocess
import time
from extract import OUT, ROOT
from player import state


def main():
    raw=json.loads((OUT/"events.jsonl").read_text().splitlines()[0])
    games=(ROOT/raw["source"]/"games.jsonl").read_text().splitlines()
    g=next(v for v in map(json.loads,games) if v["seed"]==raw["seed"] and
           (0 if v["red"]=="baseline" else 1)==raw["color"])
    viewer=1-raw["color"]
    tokens=[]
    p=subprocess.Popen([str(OUT/"engine")],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
    def send(cmd):
        p.stdin.write(cmd+"\n");p.stdin.flush()
    def wait(first):
        lines=[]
        while True:
            l=p.stdout.readline().strip()
            if not l: raise RuntimeError("no UCI response")
            lines.append(l)
            if l.split()[0]==first: return lines
    send("uci");wait("uciok")
    send("setoption name Hash value 16")
    send("isready");wait("readyok")
    send("ucinewgame")
    records=[]
    try:
        for i,e in enumerate(g["moves"]):
            tokens.append(e["public"] + (e["capturer_only"] if i%2==viewer else ""))
            if (i+1)%2!=viewer or state(tokens) is None: continue
            send("position startpos moves "+" ".join(tokens))
            start=time.perf_counter()
            send("go movetime 50"); lines=wait("bestmove")
            records.append({"ply":i+1,"wall_ms":round((time.perf_counter()-start)*1000,2),
                            "go_ms":50,"output":[l for l in lines if l.startswith("info string inferred") or l.startswith("bestmove")]})
            if len(records)>=5 or (len(records)>=2 and any("inferred" in s for s in records[-1]["output"])): break
        if not any(any("inferred" in s for s in r["output"]) for r in records):
            raise RuntimeError("no root weights exercised")
    finally:
        send("quit");p.wait()
    print(json.dumps(records,indent=2))


if __name__=="__main__": main()
