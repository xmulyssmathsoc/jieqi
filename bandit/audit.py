"""Check the seeded outcomes used in fitting and the legality of every published policy entry."""
from collections import Counter
import json
from pathlib import Path

from train import (BLACK, RED, Color, GameStatus, LIB, NativeGame, NativeRules, OUT, Setup, apply,
                   canonical, final, for_confirmation, read, seed)
from jieqi.setup import Kind


def verify_game(row, rules):
    deal_seed = seed(row["stage"], row["deal"])
    if str(deal_seed) != row["seed"]:
        raise ValueError("seed mismatch")
    truth = list(Setup.from_seed(deal_seed).board)
    board = "".join(p.code() if p else "." for p in truth)
    history = {s: [] for s in Color}
    with NativeGame(rules, board, Color.RED) as state:
        for ply, token in enumerate(row["moves"]):
            side = Color.BLACK if ply % 2 else Color.RED
            if side.value == row["color"] and ply < 2:
                if row["actual"] != token[:4] or row["context"] != canonical(history[side])[0]:
                    raise ValueError("recorded opening differs from observer's history")
            public, private = apply(truth, state, history, token[:4], side)
            if token != public + ("/" + private if private else ""):
                raise ValueError("hidden deal inconsistent")
        status = state.snapshot().status
        if status.name != row["result"] or status is GameStatus.ONGOING:
            raise ValueError("adjudication mismatch")
        correct = ((row["color"] == "red" and status is GameStatus.BLACK_LOSES) or
                   (row["color"] == "black" and status is GameStatus.RED_LOSES))
        if int(correct) != row["reward"]:
            raise ValueError("reward mismatch")


def main():
    rules = NativeRules(LIB)
    screen, confirm = read("screen"), read("confirm")
    for stage, rows, n in (("screen", screen, 24), ("confirm", confirm, 48)):
        entries = {(r["deal"], r["color"], r["arm"]) for r in rows}
        arms = {"red": RED, "black": BLACK} if stage == "screen" else {
            c.value: for_confirmation(screen, c.value) for c in Color}
        expect = {(i, c, a) for i in range(n) for c in arms for a in arms[c]}
        if entries != expect or len(rows) != len(expect):
            raise ValueError(f"incomplete or duplicate schedule: {stage}")
        for r in rows:
            verify_game(r, rules)
    policy, _ = final(screen, confirm)
    if policy != [json.loads(s) for s in (OUT.parent / "policy.jsonl").read_text().splitlines()]:
        raise ValueError("fitted estimates differ from deployed policy")
    initial = "".join(p.code() if p else "." for p in Setup.from_seed(1).board)
    for entry in policy:
        with NativeGame(rules, initial, Color.RED) as state:
            for token in entry["history"].split():
                state.advance(token[:4], Kind(token[4].upper()) if len(token) > 4 else None)
            snap = state.snapshot()
            if entry["bestmove"] not in rules.legal_moves(snap.board, snap.turn):
                raise ValueError("illegal learned response")
    print(json.dumps({"games_replayed":len(screen)+len(confirm), "screen":len(screen), "confirmation":len(confirm),
                      "entries_checked":len(policy), "plies":sum(len(r["moves"]) for r in screen+confirm)}))


if __name__ == "__main__":
    main()
