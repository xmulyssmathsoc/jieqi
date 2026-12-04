"""Exercise both routed models with full-versus-incremental assertions enabled at compile time."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "arena"))
from match import Engine


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checker", type=Path)
    p.add_argument("main_net", type=Path)
    p.add_argument("games", type=Path)
    p.add_argument("aux_nets", type=Path, nargs="+")
    p.add_argument("--anchor", type=int)
    p.add_argument("--q-margin", type=int)
    a = p.parse_args()
    rows = [json.loads(line) for line in a.games.read_text().splitlines()]
    for aux in a.aux_nets:
        options = {"EvalFile": str(a.main_net.resolve()), "EvalFileSmall": str(aux.resolve()),
                   "ChanceProbeSmall": 1, "AuxProtectPly": 3, "AuxMaxPct": 25}
        if a.anchor is not None:
            options.update(AuxAnchor=a.anchor, AuxAnchorPly=6, AuxProtectPly=0, AuxMaxPct=100)
        if a.q_margin is not None:
            options["AuxQMargin"] = a.q_margin
        engine = Engine({"path": str(a.checker.resolve()), "options": options}, 16)
        try:
            for game, ply in ((0, 0), (1, 9), (2, 20), (3, 31), (4, 37), (5, 22)):
                moves = rows[game]["moves"][:ply]
                history = [m["public"] + (m["capturer_only"] if i % 2 == len(moves) % 2 else "")
                           for i, m in enumerate(moves)]
                move, stats = engine.search(history, "go nodes 16384")
                print(aux.name, game, len(history), move, stats.get("nodes"))
        finally:
            engine.close()


if __name__ == "__main__":
    main()
