"""Measure how many recorded experimental moves came from a fixed observable-history book."""
import json
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book.policy import load, lookup


def measure(games, policy):
    hits, moves, per_game = 0, 0, Counter()
    for line in games.read_text().splitlines():
        g = json.loads(line)
        history = [[], []]
        count = 0
        for ply, ev in enumerate(g["moves"]):
            actor = ply % 2
            if g["red" if not actor else "black"] == "candidate":
                pos = "position startpos" + (" moves " + " ".join(history[actor]) if history[actor] else "")
                move = lookup(pos, policy)
                if move is not None:
                    if move != ev["public"][:4]:
                        raise ValueError(f"policy expected {move} in game {g['pair']} ply {ply}, found {ev['public']}")
                    hits += 1
                    count += 1
                moves += 1
            history[actor].append(ev["public"] + ev["capturer_only"])
            history[1 - actor].append(ev["public"])
        per_game[count] += 1
    return {"hits": hits, "candidate_moves": moves, "games_by_hit_count": dict(sorted(per_game.items()))}


if __name__ == "__main__":
    print(json.dumps(measure(Path(sys.argv[1]), load(Path(sys.argv[2]))), indent=2))
