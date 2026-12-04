"""Align public expert move labels to side-to-move observer FENs in the activation dataset."""
import argparse
import gzip
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("fens", type=Path)
    args = parser.parse_args()
    with gzip.open(args.fens, "rt") as fens:
        i = 0
        for filename in sorted(args.source.glob("*/games.jsonl.gz")):
            long_clock = filename.parent.name.startswith("f60t8-")
            for line in gzip.open(filename, "rt"):
                game = json.loads(line)
                for ply, move in enumerate(game["moves"]):
                    if ply < 4 or (ply + game["pair"]) % 3:
                        continue
                    fen = next(fens)
                    if long_clock and not move["r"]:
                        sys.stdout.write(f"{i}\t{move['m']}\t{fen}")
                    i += 1
        if next(fens, None):
            raise ValueError("FEN corpus has extra rows")


if __name__ == "__main__":
    main()
