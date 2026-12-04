"""Verify that dead pool identities leave point-mass posterior evaluations invariant."""
import argparse
import json
from pathlib import Path
import re
import subprocess

NO_DARK = "3ak4/4a4/9/9/9/9/9/9/9/3RK4"
ONE_RED = "3ak4/4a4/9/9/9/9/X8/9/9/3RK4"
TWO_RED = "3ak4/4a4/9/9/9/9/X1X6/9/9/3RK4"
CASES = [
    (NO_DARK, ("-", "r1", "R1r1", "R2N2C2p5")),
    (ONE_RED, ("P1", "P4", "P5r2a2")),
    (ONE_RED, ("R1", "R2", "R2c2")),
    (TWO_RED, ("P2", "P5", "P4r2")),
]


def eval_positions(exe, positions):
    commands = ["uci", "isready"]
    for board, pool in positions:
        commands.extend([f"position fen {board} w {pool} 0 1", "eval"])
    log = subprocess.check_output([exe], text=True, input="\n".join(commands + ["quit", ""]),
                                  cwd=Path(exe).parent, timeout=30)
    scores = [int(m[1]) for m in re.finditer(r"^classical [-\d]+ eval ([-\d]+)$", log, re.MULTILINE)]
    if len(scores) != len(positions):
        raise RuntimeError(log)
    return scores


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    results = []
    for board, pools in CASES:
        pos = [(board, pool) for pool in pools]
        old = eval_positions(a.baseline.resolve(), pos)
        new = eval_positions(a.candidate.resolve(), pos)
        if len(set(new)) != 1 or old[0] != new[0]:
            raise AssertionError(f"{board} {pools} {old} {new}")
        results.append(dict(board=board, unknown=pools, official=old, posterior=new))
    a.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
