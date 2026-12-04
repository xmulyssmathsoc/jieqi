"""Short, single-thread mixed-opening throughput check on the same 24 private-view positions."""
import argparse
import json
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "arena"))
from match import Engine


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("games", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--student", type=Path)
    p.add_argument("--pure", action="store_true")
    p.add_argument("--option", action="append", default=[], metavar="NAME=VALUE")
    p.add_argument("--depth", type=int, default=9)
    args = p.parse_args()
    moves = [json.loads(line)["moves"] for line in args.games.read_text().splitlines()]
    options = {"EvalFile": str((args.student if args.pure else args.teacher).resolve())}
    if not args.pure and args.student:
        options.update(EvalFileSmall=str(args.student.resolve()), ChanceProbeSmall=1)
    for item in args.option:
        key, sep, value = item.partition("=")
        if not sep or not key:
            p.error(f"Expected --option NAME=VALUE, got {item!r}")
        options[key] = value
    engine = Engine({"path": str(args.engine.resolve()), "options": options}, 16)
    rows = []
    try:
        for i, game in enumerate(moves):
            ply = min((i*13) % 67, len(game) - 1)
            history = [r["public"] + (r["capturer_only"] if j % 2 == ply % 2 else "")
                       for j, r in enumerate(game[:ply])]
            engine.send("ucinewgame")
            engine.send("isready")
            engine.wait("readyok", 10)
            best, stats = engine.search(history, f"go depth {args.depth}")
            rows.append(dict(game=i, ply=ply, move=best, **stats))
    finally:
        engine.close()
    nps = sum(i["nodes"] for i in rows) * 1000 / sum(i["ms"] for i in rows)
    result = dict(nodes_per_second=nps, median_ms=median(i["ms"] for i in rows), rows=rows)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(args.out.name, round(nps), result["median_ms"])


if __name__ == "__main__":
    main()
