"""Check every clock transition, replay every move and verify all adjudications."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from arena import match as arena
from research.summarize import summarize


def verify_clock(timing, side, clocks, increment, flag=False):
    initial = clocks[side]
    if timing["before_ns"] != initial:
        raise ValueError("clock discontinuity")
    w, b = (clocks[c]//1_000_000 for c in (arena.Color.RED,arena.Color.BLACK))
    if timing["go"] != f"wtime {w} btime {b} winc {increment} binc {increment}":
        raise ValueError("engine received wrong clock")
    used = timing["elapsed_ns"]
    if used < 0 or (used >= initial) != flag:
        raise ValueError("invalid timeout adjudication")
    if not flag:
        clocks[side] += increment * 1_000_000 - used
        if clocks[side] != timing["after_ns"]:
            raise ValueError("incorrect Fischer clock balance")


def audit(directory):
    cfg = json.loads((directory/"manifest.json").read_text())
    seen, all_elapsed = set(), {"candidate": [], "baseline": []}
    flag_losses, board_wins = Counter(), Counter()
    rows = [json.loads(s) for s in (directory/"games.jsonl").read_text().splitlines()]
    for row in rows:
        pair=int(row["pair"])
        expected_seed=int.from_bytes(hashlib.sha256(f"jieqi-pair-v1/{cfg['seed']}/{pair}".encode()).digest()[:8],"little")
        if int(row["seed"]) != expected_seed or not 0 <= pair < cfg["pairs"]:
            raise ValueError("seed mismatch")
        key = pair,row["red"]
        if key in seen or {row["red"],row["black"]} != {"candidate","baseline"}:
            raise ValueError("incorrect duplicate match")
        seen.add(key)
        truth=list(arena.Setup.from_seed(expected_seed).board)
        board="".join(p.code() if p else "." for p in truth)
        clocks={s:cfg["initial_ms"]*1_000_000 for s in arena.Color}
        histories={s:[] for s in arena.Color}
        with arena.NativeGame(arena.NativeRules(arena.LIB),board,arena.Color.RED) as game:
            for event in row["moves"]:
                state = game.snapshot()
                side = state.turn
                if state.status != arena.GameStatus.ONGOING:
                    raise ValueError("move after game end")
                verify_clock(event,side,clocks,cfg["increment_ms"])
                all_elapsed[row[side.value]].append(event["elapsed_ns"]/1e6)
                public, private = arena.apply(truth,game,histories,event["public"][:4],side)
                if (event["public"],event["capturer_only"]) != (public,private):
                    raise ValueError("observer history mismatch")
            state = game.snapshot()
            if row["reason"] == "FLAG":
                if state.status != arena.GameStatus.ONGOING or row["flag"]["side"] != state.turn.value:
                    raise ValueError("malformed time forfeit")
                verify_clock(row["flag"],state.turn,clocks,cfg["increment_ms"],flag=True)
                expected=0 if state.turn == arena.Color.RED else 1
                flag_losses[row[state.turn.value]]+=1
            else:
                if row["reason"] != state.status.name or state.status == arena.GameStatus.ONGOING:
                    raise ValueError("incorrect board adjudication")
                expected = {arena.GameStatus.RED_LOSES:0,arena.GameStatus.BLACK_LOSES:1,arena.GameStatus.DRAW:.5}[state.status]
                if expected != .5:
                    board_wins[row["red" if expected else "black"]] += 1
            winner = None if expected==.5 else row["red" if expected else "black"]
            if row["result"] != expected or row["winner"] != winner or row["plies"] != len(row["moves"]):
                raise ValueError("incorrect game score")
    if len(seen)!=2*cfg["pairs"]:
        raise ValueError("incomplete set")
    out=summarize(directory)
    out.update(board_wins=dict(board_wins), flags_lost=dict(flag_losses),
        candidate_board_wins_over_all_games=board_wins["candidate"]/len(seen),
        median_charged_ms={side:statistics.median(values) for side,values in all_elapsed.items()},
        audit="All boards, results, seeds, UCI clocks and nanosecond balances replay-verified.")
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    print(json.dumps(audit(parser.parse_args().directory),indent=2))
