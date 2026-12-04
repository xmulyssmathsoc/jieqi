"""Summarize wall-clock responses and last UCI search reports; retain both clocks."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median
import sys


def describe(values):
    ordered = sorted(values)
    return {"count": len(values), "mean": round(mean(values), 2), "p50": median(ordered),
            "p95": ordered[(95 * len(ordered) - 1) // 100], "max": ordered[-1]}


def timing(path):
    fields = defaultdict(lambda: defaultdict(list))
    for raw in (path / "games.jsonl").read_text().splitlines():
        game = json.loads(raw)
        for ply, entry in enumerate(game["moves"]):
            side = game["black" if ply % 2 else "red"]
            for src, label in (("ms", "response_ms"), ("time", "last_info_ms"),
                               ("nodes", "last_info_nodes"), ("depth", "last_info_depth")):
                if src in entry:
                    fields[side][label].append(entry[src])
    return {side: {k: describe(v) for k, v in measures.items()} for side, measures in fields.items()}


if __name__ == "__main__":
    print(json.dumps(timing(Path(sys.argv[1])), indent=2))
