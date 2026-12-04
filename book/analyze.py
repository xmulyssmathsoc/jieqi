"""Select common public histories and label them with a deeper independent search."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import subprocess

from .policy import canonical, MAX_PLY

START_DARK = {
    f + rank for f in "abcdfghi" for rank in ("0", "9")
} | {f + rank for f in "bh" for rank in ("2", "7")} | {
    f + rank for f in "acegi" for rank in ("3", "6")
}


def histories(moves):
    visible = [[], []]
    dark = START_DARK.copy()
    for i, event in enumerate(moves[:MAX_PLY + 1]):
        actor = i % 2
        yield canonical(visible[actor])[0]
        if event.get("rand"):
            return
        origin, target = event["m"][:2], event["m"][2:4]
        token = event["m"]
        if event["r"]:
            token += event["r"] if actor == 0 else event["r"].lower()
        visible[1 - actor].append(token)
        if target in dark:
            victim = event["c"]
            token += victim.lower() if actor == 0 else victim
        visible[actor].append(token)
        dark.discard(origin)
        dark.discard(target)


def frequencies(corpus):
    counts = Counter()
    for path in sorted(corpus.glob("results/formal/*/games.jsonl.gz")):
        with gzip.open(path, "rt") as games:
            for line in games:
                counts.update(histories(json.loads(line)["moves"]))
    if not counts:
        raise ValueError("empty corpus")
    return counts


class Oracle:
    def __init__(self, engine):
        self.proc = subprocess.Popen([str(engine.resolve())], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True, bufsize=1)
        self.send("uci")
        self.read_until("uciok")
        self.send("setoption name Threads value 1")
        self.send("setoption name Hash value 32")
        self.send("isready")
        ready = self.read_until("readyok")
        if not any("EvalFile loaded" in line or "net type" in line for line in ready):
            raise ValueError("teacher did not confirm the network")

    def send(self, line):
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def read_until(self, prefix):
        lines = []
        for line in self.proc.stdout:
            line = line.strip()
            if "ERROR" in line or "bad move" in line:
                raise ValueError(line)
            lines.append(line)
            if line.startswith(prefix):
                return lines
        raise RuntimeError("unexpected engine exit")

    def label(self, prefix, nodes):
        self.send("ucinewgame")
        self.send("position startpos" + (" moves " + prefix if prefix else ""))
        self.send("go nodes " + str(nodes))
        output = self.read_until("bestmove ")
        summary = [line for line in output if line.startswith("info depth ")]
        if not summary:
            raise ValueError("missing search info")
        best = output[-1].split()[1]
        if len(best) != 4 or best == "0000":
            raise ValueError("no playable label")
        return best, summary[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=400)
    parser.add_argument("--nodes", type=int, default=15000)
    args = parser.parse_args()
    counts = frequencies(args.corpus)
    keys = sorted(counts, key=lambda k: (-counts[k], k))[:args.limit]
    print(f"{len(keys)} selected histories from {counts['']} games", flush=True)
    done = set()
    if args.output.exists():
        for line in args.output.read_text().splitlines():
            done.add(json.loads(line)["history"])
    oracle = Oracle(args.engine)
    try:
        with args.output.open("a") as out:
            for prefix in keys:
                if prefix in done:
                    continue
                # Heavier search for positions guaranteed to recur frequently.
                nodes = args.nodes * (16 if not prefix else 4 if counts[prefix] >= 100 else 1)
                move, info = oracle.label(prefix, nodes)
                record = dict(history=prefix, frequency=counts[prefix], target_nodes=nodes,
                              bestmove=move, info=info)
                out.write(json.dumps(record, separators=(",", ":")) + "\n")
                out.flush()
    finally:
        oracle.proc.terminate()
        oracle.proc.wait()


if __name__ == "__main__":
    main()
