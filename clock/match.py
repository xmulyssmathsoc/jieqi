"""Run duplicate Jieqi matches with independent Fischer clocks and hard wall deadlines."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from arena import match as arena


def timed_move(engine, history, go, remaining):
    engine.send("position startpos" + (" moves " + " ".join(history) if history else ""))
    start = time.monotonic_ns()
    engine.send("go " + go)
    try:
        line, info = engine.wait("bestmove", remaining / 1e9)
    except TimeoutError:
        return None, {"elapsed_ns": time.monotonic_ns() - start}
    elapsed = time.monotonic_ns() - start
    metrics = {"elapsed_ns": elapsed, "ms": elapsed / 1e6}
    if elapsed >= remaining:
        return None, metrics
    move = line.split()[1] if len(line.split()) > 1 else ""
    if not arena.IDENTITY.fullmatch(move):
        raise ValueError(f"invalid move: {line}")
    for key in ("nodes", "depth", "time"):
        field = re.search(r"\b" + key + r" (\d+)\b", info)
        if field:
            metrics[key] = int(field[1])
    return move, metrics


def play(index, seed, red_player, cfg):
    red, black = arena.Color.RED, arena.Color.BLACK
    clocks = {side: cfg["initial_ms"] * 1_000_000 for side in (red, black)}
    inc = cfg["increment_ms"]
    row = dict(pair=index, seed=str(seed), red=red_player,
               black="baseline" if red_player == "candidate" else "candidate",
               moves=[], result=None, winner=None, reason=None)
    try:
        truth = list(arena.Setup.from_seed(seed).board)
        board = "".join(p.code() if p else "." for p in truth)
        histories = {s: [] for s in (red, black)}
        with ExitStack() as stack:
            game = stack.enter_context(arena.NativeGame(arena.NativeRules(arena.LIB), board, red))
            engines = {}
            for side in (red, black):
                engine = arena.Engine(cfg[row[side.value]], cfg["hash_mb"])
                stack.callback(engine.close)
                engines[side] = engine
            while True:
                state = game.snapshot()
                if state.status is not arena.GameStatus.ONGOING:
                    row["reason"] = state.status.name
                    row["result"] = {arena.GameStatus.RED_LOSES: 0, arena.GameStatus.BLACK_LOSES: 1,
                                     arena.GameStatus.DRAW: .5}[state.status]
                    break
                if len(row["moves"]) >= 1000:
                    raise ValueError("resource cap")
                side = state.turn
                before = clocks[side]
                go = (f"wtime {clocks[red]//1_000_000} btime {clocks[black]//1_000_000} "
                      f"winc {inc} binc {inc}")
                move, timing = timed_move(engines[side], histories[side], go, before)
                timing.update(go=go, before_ns=before)
                if move is None:
                    row.update(reason="FLAG", result=0 if side == red else 1,
                               flag={"side": side.value, **timing})
                    break
                public, private = arena.apply(truth, game, histories, move, side)
                clocks[side] = before - timing["elapsed_ns"] + inc * 1_000_000
                row["moves"].append(dict(public=public, capturer_only=private,
                                         after_ns=clocks[side], **timing))
            if row["result"] in (0, 1):
                row["winner"] = row["red" if row["result"] else "black"]
    except Exception as exc:
        row["reason"] = f"technical failure: {type(exc).__name__}: {exc}"
    row["plies"] = len(row["moves"])
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("protocol", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    protocol = json.loads(args.protocol.read_text())
    cfg = dict(protocol)
    for side in ("candidate", "baseline"):
        cfg[side] = arena.engine_spec(ROOT/protocol[side]["path"], [
            f"EvalFile={ROOT / protocol['nnue']}",
            *(f"{k}={v}" for k,v in protocol[side]["options"].items())])
    cfg.update(runner_sha256=arena.sha(__file__), referee_sha256=arena.sha(arena.LIB),
               arena_source_sha256=arena.sha(arena.__file__))
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != cfg:
        raise ValueError("changed components or configuration")
    manifest.write_text(json.dumps(cfg, indent=2) + "\n")
    progress = args.out / "games.jsonl"
    rows = []
    completed = set()
    if progress.exists():
        rows = [json.loads(line) for line in progress.read_text().splitlines()]
        completed = {(r["pair"],r["red"]) for r in rows}
        if len(completed) != len(rows):
            raise ValueError("duplicate game on resume")
    with progress.open("a") as log:
        for i in range(cfg["pairs"]):
            seed = int.from_bytes(hashlib.sha256(f"jieqi-pair-v1/{cfg['seed']}/{i}".encode()).digest()[:8], "little")
            order = ("candidate", "baseline") if i%2 == 0 else ("baseline", "candidate")
            for red_player in order:
                if (i, red_player) in completed:
                    continue
                row = play(i,seed,red_player,cfg)
                log.write(json.dumps(row,separators=(",",":"))+"\n")
                log.flush()
                rows.append(row)
                print(len(rows),row["winner"],row["reason"],row["plies"],flush=True)
    totals = Counter("technical" if r["result"] is None else (r["winner"] or "draw") for r in rows)
    summary = dict(wins=totals["candidate"], draws=totals["draw"], losses=totals["baseline"],
                   technical=totals["technical"], scheduled=len(rows),
                   candidate_board_wins=sum(r["winner"]=="candidate" and r["reason"]!="FLAG" for r in rows),
                   flags_by_loser=dict(Counter(r[r["flag"]["side"]] for r in rows if r["reason"]=="FLAG")),
                   win_rate=totals["candidate"]/len(rows))
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    return int(bool(summary["technical"]))


if __name__ == "__main__":
    raise SystemExit(main())
