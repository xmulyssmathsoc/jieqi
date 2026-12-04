#!/usr/bin/env python3
"""UCI player using the visible number of dark pieces to calibrate risk."""
import json
from pathlib import Path
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PARAMS = json.loads((HERE / "scale.json").read_text())["bins"]
START = "xxxxkxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXKXXXX"


def hidden_count(command):
    fields = command.split()
    board = START if fields[1] == "startpos" else fields[2]
    dark = set()
    for rank, row in enumerate(reversed(board.split("/"))):
        file = 0
        for piece in row:
            if piece.lower() == "x":
                dark.add(chr(ord("a") + file) + str(rank))
            file += int(piece) if piece.isdigit() else 1
    if "moves" in fields:
        for move in fields[fields.index("moves")+1:]:
            dark.discard(move[:2])
            dark.discard(move[2:4])
    return len(dark)


def main():
    program = os.environ.get("JIEQI_CALIBRATION_ENGINE", HERE.parent/".cache/AB-JChess-20261127/abjchess-android-x86_64")
    previous = None
    with subprocess.Popen([program],cwd=Path(program).parent,stdin=subprocess.PIPE,text=True) as engine:
        for command in sys.stdin:
            if command.startswith("position "):
                k = PARAMS[min(hidden_count(command)//5,5)]["scale"]
                if k != previous:
                    engine.stdin.write(f"setoption name ChanceK value {k}\n")
                    previous = k
            engine.stdin.write(command)
            engine.stdin.flush()
            if command.strip() == "quit":
                break
        engine.stdin.close()
        return engine.wait()


if __name__ == "__main__":
    raise SystemExit(main())
