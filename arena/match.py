"""Paired Jieqi matches on private deals, with a native referee and strict observer UCI."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "referee"))
from jieqi.native import GameStatus, NativeGame, NativeRules
from jieqi.setup import Color, Piece, Setup, square

LIB = Path(os.environ.get("JIEQI_NATIVE_LIBRARY", HERE / "build/libjieqi_rules.so"))
IDENTITY = re.compile(r"([a-i][0-9])([a-i][0-9])$")
FAILURES = ("bad move", "bad fen", "error", "invalid", "unknown option", "evalfile load failed")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def engine_spec(path, raw_options):
    exe = Path(path).resolve(strict=True)
    options = {}
    files = {"engine": sha(exe)}
    for item in raw_options:
        key, equals, value = item.partition("=")
        if not equals or not key or key.lower() in {"hash", "threads", "ponder", "nodestime"}:
            raise ValueError(f"invalid engine option: {item}")
        if key.lower() == "evalfile":
            value = str(Path(value).resolve(strict=True))
            files[key] = sha(value)
        options[key] = value
    return {"path": str(exe), "options": options, "sha256": files}


class Engine:
    def __init__(self, spec, hash_mb):
        self.proc = subprocess.Popen([spec["path"]], cwd=Path(spec["path"]).parent, text=True,
                                     bufsize=1, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, errors="replace")
        self.lines = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        try:
            self.send("uci")
            self.wait("uciok", 45, check=False)
            for key, val in {"Threads": 1, "Hash": hash_mb, **spec["options"]}.items():
                self.send(f"setoption name {key} value {val}")
            self.send("isready")
            self.wait("readyok", 45)
            self.send("ucinewgame")
            self.send("isready")
            self.wait("readyok", 45)
        except BaseException:
            self.close()
            raise

    def _read(self):
        for line in self.proc.stdout:
            self.lines.put(line.rstrip())
        self.lines.put(None)

    def send(self, cmd):
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def wait(self, prefix, timeout, check=True):
        deadline = time.monotonic() + timeout
        info = ""
        while True:
            try:
                line = self.lines.get(timeout=max(0, deadline - time.monotonic()))
            except queue.Empty:
                raise TimeoutError(f"timeout waiting for {prefix}") from None
            if line is None:
                raise RuntimeError(f"engine exited before {prefix}: {info}")
            if check and line.lower().startswith(tuple("info string " + e for e in FAILURES)):
                raise RuntimeError(line)
            if line.startswith("info "):
                info = line
            if line == prefix or line.startswith(prefix + " "):
                return line, info

    def search(self, history, go):
        self.send("position startpos" + (" moves " + " ".join(history) if history else ""))
        self.send("go " + go)
        start = time.monotonic()
        line, info = self.wait("bestmove", 90)
        move = line.split()[1]
        if not IDENTITY.fullmatch(move):
            raise RuntimeError(f"invalid bestmove: {line}")
        details = {"ms": round((time.monotonic() - start) * 1000, 2)}
        for key in ("nodes", "depth", "time"):
            field = re.search(r"\b" + key + r" ([0-9]+)\b", info)
            if field:
                details[key] = int(field[1])
        return move, details

    def close(self):
        if self.proc.poll() is None:
            try:
                self.send("quit")
                self.proc.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()
                self.proc.wait()
        self.proc.stdin.close()
        self.proc.stdout.close()


def apply(truth, game, history, move, side):
    src, dst = square(move[:2]), square(move[2:])
    mover, victim = truth[src], truth[dst]
    if not mover or mover.color is not side:
        raise ValueError(f"invalid origin: {move}")
    reveal = mover.kind if mover.hidden else None
    game.advance(move, reveal)
    public = move + (mover.code(reveal=True) if reveal else "")
    private = victim.code(reveal=True) if victim and victim.hidden else ""
    history[side].append(public + private)
    history[side.opponent].append(public)
    truth[src] = None
    truth[dst] = Piece(side, mover.kind, False)
    return public, private


def play(index, seed, red, cfg):
    row = dict(pair=index, seed=str(seed), red=red, black="baseline" if red == "candidate" else "candidate",
               moves=[], result=None, winner=None, reason=None)
    try:
        truth = list(Setup.from_seed(seed).board)
        board = "".join(p.code() if p else "." for p in truth)
        history = {Color.RED: [], Color.BLACK: []}
        with ExitStack() as stack:
            game = stack.enter_context(NativeGame(NativeRules(LIB), board, Color.RED))
            engines = {}
            for side in Color:
                who = row[side.value]
                engine = Engine(cfg[who], cfg["hash_mb"])
                stack.callback(engine.close)
                engines[side] = engine
            while True:
                snap = game.snapshot()
                if snap.status is not GameStatus.ONGOING:
                    row["reason"] = snap.status.name
                    row["result"] = {GameStatus.RED_LOSES: 0, GameStatus.BLACK_LOSES: 1, GameStatus.DRAW: 0.5}[snap.status]
                    if row["result"] != 0.5:
                        row["winner"] = row["red" if row["result"] else "black"]
                    break
                if len(row["moves"]) >= 1000:
                    raise RuntimeError("resource cap reached")
                side = snap.turn
                move, details = engines[side].search(history[side], cfg["go"])
                public, private = apply(truth, game, history, move, side)
                row["moves"].append({"public": public, "capturer_only": private, **details})
    except Exception as exc:
        row["reason"] = f"technical failure: {type(exc).__name__}: {exc}"
    row["plies"] = len(row["moves"])
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for side in ("candidate", "baseline"):
        ap.add_argument("--" + side, required=True)
        ap.add_argument("--" + side + "-option", action="append", default=[])
    limits = ap.add_mutually_exclusive_group(required=True)
    limits.add_argument("--nodes", type=int)
    limits.add_argument("--movetime", type=int, metavar="MS")
    ap.add_argument("--pairs", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--hash", type=int, default=16)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if min(args.nodes or args.movetime or 0, args.jobs, args.pairs, args.hash) <= 0:
        ap.error("budgets, jobs, hash and pairs must be positive")
    cfg = {side: engine_spec(getattr(args, side), getattr(args, side + "_option")) for side in ("baseline", "candidate")}
    go = f"nodes {args.nodes}" if args.nodes else f"movetime {args.movetime}"
    cfg.update(go=go, hash_mb=args.hash, threads=1, ponder=False, jobs=args.jobs, pairs=args.pairs, seed=args.seed,
               referee_sha256=sha(LIB), runner_sha256=sha(__file__))
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "manifest.json"
    if manifest.exists():
        if cfg != json.loads(manifest.read_text()):
            raise SystemExit("run configuration changed; choose a new output directory")
    else:
        with manifest.open("x") as f:
            json.dump(cfg, f, indent=2)
            f.write("\n")
    output = args.out / "games.jsonl"
    seeds = [int.from_bytes(hashlib.sha256(f"jieqi-pair-v1/{args.seed}/{i}".encode()).digest()[:8], "little")
             for i in range(args.pairs)]
    jobs = {(i, side) for i in range(args.pairs) for side in ("candidate", "baseline")}
    rows = []
    if output.exists():
        for line in output.read_text().splitlines():
            row = json.loads(line)
            job = row["pair"], row["red"]
            if job not in jobs or row["seed"] != str(seeds[job[0]]):
                raise ValueError("invalid or duplicate game")
            jobs.remove(job)
            rows.append(row)
    with output.open("a") as f, ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = [executor.submit(play, i, seeds[i], red, cfg) for i, red in sorted(jobs)]
        for fut in as_completed(futures):
            row = fut.result()
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
            f.flush()
            rows.append(row)
            print(f"{len(rows)}/{2 * args.pairs} pair={row['pair']} red={row['red']} plies={row['plies']} "
                  f"winner={row['winner']} {row['reason']}", flush=True)
    counts = Counter("technical" if r["result"] is None else (r["winner"] or "draw") for r in rows)
    summary = dict(wins=counts["candidate"], draws=counts["draw"], losses=counts["baseline"],
                   technical=counts["technical"], scheduled=2 * args.pairs,
                   win_rate=counts["candidate"] / len(rows))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    return int(bool(counts["technical"]))


if __name__ == "__main__":
    raise SystemExit(main())
