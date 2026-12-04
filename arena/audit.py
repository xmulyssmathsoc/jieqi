"""Replay and validate each finished game against its seeded deal and independent adjudicator."""
import argparse
import hashlib
import json
from pathlib import Path

from match import Color, GameStatus, LIB, NativeGame, NativeRules, Setup, apply


def audit(directory):
    cfg = json.loads((directory / "manifest.json").read_text())
    outcomes = {GameStatus.RED_LOSES: 0, GameStatus.BLACK_LOSES: 1, GameStatus.DRAW: 0.5}
    seen = set()
    for line in (directory / "games.jsonl").read_text().splitlines():
        row = json.loads(line)
        pair = row["pair"]
        if not 0 <= pair < cfg["pairs"] or (pair, row["red"]) in seen:
            raise ValueError("invalid pair number or repeated game")
        if {row["red"], row["black"]} != {"candidate", "baseline"}:
            raise ValueError("invalid players")
        seen.add((pair, row["red"]))
        seed = int.from_bytes(hashlib.sha256(f"jieqi-pair-v1/{cfg['seed']}/{pair}".encode()).digest()[:8], "little")
        if row["seed"] != str(seed):
            raise ValueError("wrong deal seed")
        truth = list(Setup.from_seed(seed).board)
        board = "".join(p.code() if p else "." for p in truth)
        history = {s: [] for s in Color}
        with NativeGame(NativeRules(LIB), board, Color.RED) as game:
            for ply, e in enumerate(row["moves"]):
                side = Color.RED if ply % 2 == 0 else Color.BLACK
                public, private = apply(truth, game, history, e["public"][:4], side)
                if (public, private) != (e["public"], e["capturer_only"]):
                    raise ValueError(f"reveal mismatch at ply {ply + 1}")
            status = game.snapshot().status
            if status not in outcomes or row["reason"] != status.name or row["result"] != outcomes[status]:
                raise ValueError(f"game {pair}/{row['red']} has a technical failure or result mismatch")
            expected = {0: row["black"], 1: row["red"], 0.5: None}[outcomes[status]]
            if row["winner"] != expected or row["plies"] != len(row["moves"]):
                raise ValueError("winner or ply count mismatch")
    if len(seen) != 2 * cfg["pairs"]:
        raise ValueError("missing scheduled games")
    print(f"{len(seen)} games, {cfg['pairs']} complete colour-swapped pairs replayed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    audit(parser.parse_args().directory)
