"""Replay player-visible UCI tokens and verify every stored opening move in a match."""
import argparse
from collections import Counter
import json
from pathlib import Path
from .policy import load, lookup


def measure(games, policy):
    hits = Counter()
    decisions = 0
    for line in games.read_text().splitlines():
        game = json.loads(line)
        histories = {s: [] for s in ("candidate", "baseline")}
        colors = [game["red"], game["black"]]
        for i, event in enumerate(game["moves"]):
            actor, other = colors[i % 2], colors[(i + 1) % 2]
            if actor == "candidate":
                decisions += 1
                history = " ".join(histories[actor])
                position = "position startpos" + (" moves " + history if history else "")
                move = lookup(position, policy)
                if move:
                    if move != event["public"][:4]:
                        raise ValueError(f"book mismatch in pair {game['pair']} at ply {i}")
                    hits[i] += 1
            histories[actor].append(event["public"] + event["capturer_only"])
            histories[other].append(event["public"])
    return {"book_hits": sum(hits.values()), "candidate_moves": decisions,
            "hits_by_ply": dict(sorted(hits.items()))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("games", type=Path)
    parser.add_argument("policy", type=Path)
    args = parser.parse_args()
    print(json.dumps(measure(args.games, load(args.policy)), indent=2))
