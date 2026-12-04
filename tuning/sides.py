#!/usr/bin/env python3
"""Use selective red search and lean black search in the official UCI engine."""
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent / ".cache/AB-JChess-20261127/abjchess-android-x86_64"
PROFILES = json.loads((HERE / "profiles.json").read_text())
# Cover the union so a GUI may analyze both colors using one engine process.
DEFAULTS = {"RazorMargin": 511, "QsDarkPly": 4, "QsTTMove": 0, "CapLmr": 0,
            "CorrHist": 0, "ChanceMixSkip": 0, "CheckExt": 1, "SeeQuietOrder": 0}


def side(words):
    if len(words) < 2:
        return None
    if words[1] == b"startpos":
        black = False
    elif words[1] == b"fen" and len(words) >= 4:
        black = words[3] == b"b"
    else:
        return None
    if b"moves" in words:
        black ^= bool((len(words) - words.index(b"moves") - 1) % 2)
    return "lean" if black else "selective"


def main():
    active = None
    with subprocess.Popen([ENGINE], stdin=subprocess.PIPE) as engine:
        try:
            for line in sys.stdin.buffer:
                words = line.split()
                if words[:1] == [b"position"]:
                    profile = side(words)
                    if profile is not None and profile != active:
                        for key, val in (DEFAULTS | PROFILES[profile]).items():
                            engine.stdin.write(f"setoption name {key} value {val}\n".encode())
                        active = profile
                engine.stdin.write(line)
                engine.stdin.flush()
                if words == [b"quit"]:
                    break
        except BrokenPipeError:
            pass
        finally:
            engine.stdin.close()
        return engine.wait()


if __name__ == "__main__":
    sys.exit(main())
