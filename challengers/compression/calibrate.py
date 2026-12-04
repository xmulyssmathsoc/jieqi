"""Estimate one-sided student overestimation on public training positions for stand-pat routing."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "model" / "distill"))
from fit import forward
from student import Hnn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--activation", type=Path, help="Corrected product features of a projected network")
    args = parser.parse_args()
    net = Hnn(args.teacher)
    profile = json.loads(args.profile.read_text())
    with np.load(args.data) as data:
        train = data["train"].astype(bool)
        bucket, meta = data["bucket"][train], data["meta"][train]
        x = (np.load(args.activation, mmap_mode="r") if args.activation else data["x"])[train]
    selected = np.asarray(profile["pairs"])
    x = x[:, np.r_[selected, 384 + selected]].astype("f8")
    heads, bias = np.asarray(profile["heads"]), np.asarray(profile["bias"])
    diff = np.zeros(len(x))
    for b in range(16):
        mask = bucket == b
        if np.any(mask):
            value, _ = forward(x[mask] @ heads[b].T + bias[b], net.tails[b], meta[mask])
            diff[mask] = value - meta[mask, 1]
    def quantiles(a):
        return {str(n): float(np.percentile(a, n)) for n in (50, 75, 85, 90, 95, 99)}
    report = dict(training_rows=len(x), signed_student_minus_teacher=quantiles(diff),
                  by_stack={int(b): quantiles(diff[bucket == b]) for b in np.unique(bucket)})
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(args.profile.name, report["signed_student_minus_teacher"])


if __name__ == "__main__":
    main()
