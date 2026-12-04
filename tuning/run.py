"""Run one paired search-parameter development match against the official engine."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("profile")
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--pairs", type=int, required=True)
parser.add_argument("--nodes", type=int, default=2048)
parser.add_argument("--engine", type=Path, default=ROOT / ".cache/AB-JChess-20261127/abjchess-android-x86_64")
args = parser.parse_args()
profiles = json.loads((ROOT / "tuning/profiles.json").read_text())
out = ROOT / "tuning" / f"{args.profile}-n{args.nodes}-s{args.seed}"
out.mkdir(exist_ok=True)
opt = []
for key, value in profiles[args.profile].items():
    opt.extend(["--candidate-option", f"{key}={value}"])
net = args.engine.parent / "abjchess-20261127.nnue"
with (out / "progress.log").open("a") as log:
    subprocess.run([sys.executable, str(ROOT / "arena/match.py"),
        "--candidate", str(args.engine), "--baseline", str(args.engine),
        "--candidate-option", f"EvalFile={net}", "--baseline-option", f"EvalFile={net}",
        *opt, "--jobs", "1", "--pairs", str(args.pairs), "--nodes", str(args.nodes),
        "--seed", str(args.seed), "--hash", "16", "--out", str(out)],
        cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT)
