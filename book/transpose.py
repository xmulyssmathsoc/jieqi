"""Generalize pure reveal sequences by commuting moves that yield the same visible board."""
import argparse
from collections import defaultdict
from itertools import permutations
import json
from pathlib import Path
from .analyze import START_DARK
from .policy import canonical, reflect

OCCUPIED = START_DARK | {"e0", "e9"}


def equivalents(history, move):
    seq = history.split()
    src = {token[:2] for token in seq}
    dst = {token[2:4] for token in seq}
    if (len(seq) < 3 or len(src) != len(seq) or not src.issubset(START_DARK)
            or len(dst) != len(seq) or dst & OCCUPIED
            or any(len(t) != 5 for t in seq)):
        return
    # Destinations are all distinct and were unoccupied at the start. Every
    # participant revealed exactly once. Permuting the moves within each colour
    # preserves the final board and both urns; runtime matches only legal histories.
    for red in permutations(seq[::2]):
        for black in permutations(seq[1::2]):
            reordered = [None] * len(seq)
            reordered[::2], reordered[1::2] = red, black
            key, flipped = canonical(reordered)
            if key != history:
                yield key, reflect(move) if flipped else move


def compile_book(src, target):
    exact = {}
    proposals = defaultdict(set)
    for line in src.read_text().splitlines():
        record = json.loads(line)
        hist, move = record["history"], record["bestmove"]
        exact[hist] = move
        for key, normal in equivalents(hist, move):
            proposals[key].add(normal)
    extras = {k: next(iter(v)) for k, v in proposals.items() if len(v) == 1 and k not in exact}
    result = {**extras, **exact}
    with target.open("w") as out:
        for key, mv in sorted(result.items()):
            print(json.dumps({"history": key, "bestmove": mv}, separators=(",", ":")), file=out)
    return {"searched": len(exact), "extra_histories": len(extras), "total": len(result),
            "ambiguous_extra_skipped": sum(len(v) > 1 and k not in exact for k, v in proposals.items())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(compile_book(args.source, args.output)))
