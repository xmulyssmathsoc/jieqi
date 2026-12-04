"""Compare auxiliary static evaluations to the full net on positions sampled from development games."""
import argparse
import json
from pathlib import Path
import sys
import statistics

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "arena"))
from match import Engine


def collect(rows, binary, big, aux):
    cfg = {"path": str(binary), "options": {"EvalFile": str(big), "EvalFileSmall": str(aux)}}
    engine = Engine(cfg, 16)
    try:
        for index, row in enumerate(rows):
            moves = row["moves"]
            for ply in range(len(moves)):
                if ply % 8 not in (0, 5):
                    continue
                history = [m["public"] + (m["capturer_only"] if i % 2 == ply % 2 else "")
                           for i, m in enumerate(moves[:ply])]
                cmd = "position startpos" + (" moves " + " ".join(history) if history else "")
                engine.send(cmd)
                engine.send("dualeval")
                line, _ = engine.wait("dualhnn", 3)
                fields = line.split()
                yield {"game": index, "ply": ply, "full_cp": int(fields[2]), "aux_cp": int(fields[4])}
    finally:
        engine.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("games", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--binary", type=Path, required=True)
    ap.add_argument("--main-net", type=Path, required=True)
    ap.add_argument("--aux-net", type=Path, required=True)
    args = ap.parse_args()
    games = [json.loads(line) for line in args.games.read_text().splitlines()]
    positions = list(collect(games, args.binary.resolve(), args.main_net.resolve(), args.aux_net.resolve()))
    diffs = [abs(pos["full_cp"] - pos["aux_cp"]) for pos in positions]
    data = {"games": len(games), "positions": len(diffs), "mae_cp": statistics.mean(diffs),
            "median_abs_cp": statistics.median(diffs), "rows": positions}
    args.output.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(args.aux_net, len(diffs), round(data["mae_cp"], 2), data["median_abs_cp"])


if __name__ == "__main__":
    main()
