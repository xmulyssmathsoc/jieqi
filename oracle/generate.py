"""Offline AB teacher. Average fresh searches of all public reveal branches for shortlisted actions."""
from argparse import ArgumentParser
from collections import Counter
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from book.policy import canonical, reflect
from book.analyze import START_DARK

INVENTORY = {"R": 2, "A": 2, "C": 2, "P": 5, "N": 2, "B": 2}


class Teacher:
    def __init__(self, exe, net):
        self.process = subprocess.Popen([str(exe.resolve())], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        cwd=exe.parent, text=True, bufsize=1)
        self.ask("uci", "uciok")
        self.send("setoption name Threads value 1")
        self.send("setoption name Hash value 32")
        self.send(f"setoption name EvalFile value {net.resolve()}")
        self.ask("isready", "readyok")

    def send(self, line):
        self.process.stdin.write(line + "\n")
        self.process.stdin.flush()

    def ask(self, line, end):
        self.send(line)
        out = []
        for raw in self.process.stdout:
            s = raw.strip()
            if s.startswith(("info string bad", "info string ERROR", "info string invalid")):
                raise ValueError(s)
            out.append(s)
            if s == end or s.startswith(end + " "):
                return out
        raise RuntimeError("teacher stopped")

    def position(self, history):
        self.send("ucinewgame")
        self.send("position startpos" + (" moves " + history if history else ""))

    def search(self, history, budget, subset=None):
        self.position(history)
        start = time.monotonic()
        clause = "" if subset is None else " searchmoves " + " ".join(subset)
        lines = self.ask(f"go nodes {budget}{clause}", "bestmove")
        info = next(x for x in reversed(lines) if x.startswith("info depth") and " score " in x)
        regex = re.search(r"score (cp|mate) (-?\d+)", info)
        value = int(regex[2])
        if regex[1] == "mate":
            value = 25000 if value > 0 else -25000
        return {"move": lines[-1].split()[1], "score": value, "target": budget, "info": info,
                "wall_ms": round((time.monotonic()-start) * 1000, 2)}


def dark_and_urn(history):
    dark = set(START_DARK)
    hands = [INVENTORY.copy(), INVENTORY.copy()]
    for i, token in enumerate(history.split()):
        if token[2:4] in dark:
            raise ValueError("repertoire expansions stop before an unobserved dark capture")
        if token[:2] in dark:
            hands[i % 2][token[4].upper()] -= 1
        dark.discard(token[:2])
        dark.discard(token[2:4])
    return dark, hands[len(history.split()) % 2]


def successors(history, move):
    dark, urn = dark_and_urn(history)
    # The successor is controlled by the victim, who never sees an eaten dark identity.
    if move[:2] not in dark:
        return [(1, (history + " " + move).strip())]
    red = len(history.split()) % 2 == 0
    return [(n, (history + " " + move + (k if red else k.lower())).strip()) for k, n in urn.items() if n]


def teach(oracle, history, budget, top, forks):
    oracle.position(history)
    choices = oracle.ask("moves", "moves")[-1].split()[1:]
    candidates = []
    for j in range(top):
        if not choices:
            break
        proposal = oracle.search(history, budget, choices if j else None)
        mv = proposal["move"]
        candidates.append({"proposal": proposal, "move": mv})
        choices.remove(mv)
        if not history and reflect(mv) in choices:
            choices.remove(reflect(mv))
    if forks:
        for c in candidates:
            scores = []
            for n, child in successors(history, c["move"]):
                search = oracle.search(child, budget)
                scores.append({"count": n, "state": child, **search})
            # Negate the opponent's score before mapping to expected outcome.
            c["successors"] = scores
            c["value"] = sum(x["count"] / (1 + math.exp(x["score"] / 430)) for x in scores) / sum(x["count"] for x in scores)
        candidates.sort(key=lambda x: -x["value"])
    return {"history": history, "bestmove": candidates[0]["move"], "alternatives": candidates}


def main():
    ap = ArgumentParser()
    ap.add_argument("--engine", required=True, type=Path)
    ap.add_argument("--net", required=True, type=Path)
    ap.add_argument("--development", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    counts = Counter()
    for l in args.development.read_text().splitlines():
        g = json.loads(l)
        # Only public first and second non-captures; no hidden truth or seed as features.
        prefix = []
        dark = set(START_DARK)
        for event in g["moves"][:4]:
            tok = event["public"]
            if tok[2:4] in dark:
                break
            dark.discard(tok[:2])
            prefix.append(tok)
            counts[canonical(prefix)[0]] += 1
    done = {}
    if args.out.exists():
        done = {e["history"]: e for e in (json.loads(l) for l in args.out.read_text().splitlines())}
    oracle = Teacher(args.engine, args.net)
    with args.out.open("a") as out:
        def add(h, budget, top, forks):
            if h not in done:
                e = teach(oracle, h, budget, top, forks)
                done[h] = e
                print(json.dumps(e, separators=(",", ":")), file=out, flush=True)
                print(f'{len(done)} history="{h}" budget={budget} best={e["bestmove"]}', flush=True)
            return done[h]["bestmove"]
        try:
            root = add("", 450_000, 4, True)
            # Cover all first-reveal identities for our and the opponent's preferred roots.
            first = sorted({canonical([m])[0] for m in (root, "a3a4")})
            for move in first:
                for _, child in successors("", move):
                    black = add(child, 250_000, 3, True)
                    dark, _ = dark_and_urn(child)
                    if black[2:4] not in dark:
                        for _, grandchild in successors(child, black):
                            add(canonical(grandchild.split())[0], 325_000, 1, False)
            # Add common public branches encountered in the pre-existing development matches.
            for h, count in counts.most_common():
                if len(h.split()) >= 2:
                    add(h, 200_000 * min(count, 3), 1, False)
        finally:
            oracle.process.terminate()
            oracle.process.wait()


if __name__ == "__main__":
    main()
