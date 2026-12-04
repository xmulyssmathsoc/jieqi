"""Summarize complete, color-swapped Jieqi matches and their paired uncertainty."""
import argparse
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def summarize(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    games = [json.loads(line) for line in (folder / "games.jsonl").read_text().splitlines()]
    by_pair = defaultdict(dict)
    totals = Counter()
    colors = {"red": Counter(), "black": Counter()}
    times = {"candidate": [], "baseline": []}
    for game in games:
        red = game["red"]
        pair = by_pair[game["pair"]]
        if red in pair:
            raise ValueError("duplicate color assignment")
        pair[red] = game
        if game["result"] is None:
            outcome = "technical"
        elif game["winner"] == "candidate":
            outcome = "wins"
        elif game["winner"] == "baseline":
            outcome = "losses"
        else:
            outcome = "draws"
        totals[outcome] += 1
        colors["red" if red == "candidate" else "black"][outcome] += 1
        for ply, move in enumerate(game["moves"]):
            times[game["black"] if ply % 2 else red].append(move["ms"])
    pair_wins = []
    for pair in by_pair.values():
        if set(pair) == {"candidate", "baseline"} and all(g["result"] is not None for g in pair.values()):
            if len({g["seed"] for g in pair.values()}) != 1:
                raise ValueError("colors did not play the same deal")
            pair_wins.append(sum(g["winner"] == "candidate" for g in pair.values()))
    complete = len(pair_wins) == manifest["pairs"] and len(games) == 2 * manifest["pairs"]
    out = {"played": len(games), "planned": 2 * manifest["pairs"], "valid_complete_pairs": len(pair_wins),
           "complete": complete, **{key: totals[key] for key in ("wins", "draws", "losses", "technical")},
           "by_candidate_color": colors,
           "median_response_ms": {name: statistics.median(t) if t else None for name, t in times.items()}}
    if complete:
        rng = random.Random(20261204)
        n = len(pair_wins)
        rates = sorted(sum(rng.choices(pair_wins, k=n)) / (2*n) for _ in range(20000))
        out.update(win_rate=totals["wins"] / len(games),
                   score_rate=(totals["wins"] + 0.5 * totals["draws"]) / len(games),
                   paired_bootstrap_95=[rates[499], rates[19499]])
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(summarize(parser.parse_args().folder), indent=2))
