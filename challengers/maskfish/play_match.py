"""Launch the pinned retuned Maskfish on the project referee; arguments select the match budget."""
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
CANDIDATE = PROJECT / ".cache/maskfish-261201"
BASELINE = PROJECT / ".cache/AB-JChess-20261127"


def main():
    options = json.loads((HERE / "retuned.json").read_text())
    command = [sys.executable, str(PROJECT / "arena/match.py"),
               "--candidate", str(CANDIDATE / "maskfish"),
               "--candidate-option", f"EvalFile={CANDIDATE / 'maskfish.nnue'}",
               "--baseline", str(BASELINE / "abjchess-android-x86_64"),
               "--baseline-option", f"EvalFile={BASELINE / 'abjchess-20261127.nnue'}"]
    for key, value in options.items():
        command.extend(["--candidate-option", f"{key}={value}"])
    return subprocess.run(command + sys.argv[1:]).returncode


if __name__ == "__main__":
    raise SystemExit(main())
