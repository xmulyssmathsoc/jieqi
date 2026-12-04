"""Summarize wall time measured by the referee at both UCI endpoints."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median


def summary(moves):
    ordered = sorted(m["ms"] for m in moves)
    return {
        "moves": len(ordered),
        "mean_wall_ms": mean(ordered),
        "median_wall_ms": median(ordered),
        "p95_wall_ms": ordered[int((len(ordered) - 1) * .95)],
        "mean_nodes": mean(m["nodes"] for m in moves),
        "median_nodes": median(m["nodes"] for m in moves),
        "median_last_reported_depth": median(m["depth"] for m in moves),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("match", type=Path)
    folder = parser.parse_args().match
    groups = defaultdict(list)
    for line in (folder / "games.jsonl").read_text().splitlines():
        game = json.loads(line)
        for ply, move in enumerate(game["moves"]):
            actor = game["red" if ply % 2 == 0 else "black"]
            groups[actor].append(move)
    print(json.dumps({k: summary(v) for k, v in sorted(groups.items())}, indent=2))


if __name__ == "__main__":
    main()
