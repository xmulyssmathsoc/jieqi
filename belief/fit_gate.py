"""Select a live-urn inference gate on by-deal split paired development games only."""
from collections import defaultdict
from hashlib import sha256
import gzip
import io
import json
from math import exp
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "belief"
BASE = ROOT / ".cache/AB-JChess-20261127/abjchess-android-x86_64"
POST = ROOT / ".cache/live-urn/bin/abjchess-x86-64-avx512icl"


def samples():
    for logfile in sorted((ROOT / "tuning").glob("*/games.jsonl")):
        for line in logfile.read_text().splitlines():
            g = json.loads(line)
            if g["result"] is None:
                continue
            seed = g["seed"]
            split = "validation" if sha256(("posterior-gate-split/" + seed).encode()).digest()[0] < 64 else "train"
            offset = int.from_bytes(sha256((logfile.parent.name + seed + g["red"]).encode()).digest()[:2], "big") % 10
            dark = 30
            privately_taken = [0, 0]
            histories = [[], []]
            for ply, move in enumerate(g["moves"]):
                color = ply % 2
                # Current player did not see identities of the dark men the opponent captured.
                missing = privately_taken[1 - color]
                if ply % 10 == offset and missing and ply < 160:
                    yield dict(seed=seed, split=split, history=" ".join(histories[color]), dark=dark,
                               missing=missing, target=g["result"] if color == 0 else 1 - g["result"])
                public, private = move["public"], move["capturer_only"]
                dark -= (len(public) > 4) + bool(private)
                privately_taken[color] += bool(private)
                histories[color].append(public + private)
                histories[1 - color].append(public)


def evaluate(exe, histories):
    commands = ["uci", "isready"]
    for h in histories:
        commands.extend(["position startpos moves " + h, "eval"])
    proc = subprocess.run([exe], input="\n".join(commands + ["quit", ""]), text=True,
                          stdout=subprocess.PIPE, check=True, cwd=exe.parent)
    lines = proc.stdout.splitlines()
    unexpected = [s for s in lines if s.startswith(("info string bad", "info string ERROR"))]
    if unexpected:
        raise ValueError(unexpected[:2])
    scores = [int(m[1]) for line in lines if (m := re.fullmatch(r"classical [-\d]+ eval ([-\d]+)", line))]
    if len(scores) != len(histories):
        raise ValueError(f"expected {len(histories)} evaluations, got {len(scores)}")
    return dict(zip(histories, scores))


def main():
    rows = list(samples())
    histories = sorted({r["history"] for r in rows})
    baseline, posterior = (evaluate(exe, histories) for exe in (BASE, POST))
    grouped = defaultdict(list)
    with (HERE / "gate-training.jsonl.gz").open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as sink, io.TextIOWrapper(sink) as out:
        for r in rows:
            h = r["history"]
            r["old"], r["new"] = baseline[h], posterior[h]
            grouped[r["split"]].append(r)
            print(json.dumps(r, separators=(",", ":")), file=out)
    def loss(split, dark, minimum):
        error = 0.0
        for r in grouped[split]:
            x = r["new"] if r["dark"] <= dark and r["missing"] >= minimum else r["old"]
            probability = 1 / (1 + exp(-x / 430))
            error += (probability - r["target"]) ** 2
        return error / len(grouped[split])
    grid = [{"max_dark": d, "min_missing": m, "train_brier": loss("train", d, m)}
            for d in (-1, 0, 3, 6, 10, 16, 30) for m in (1, 2, 3)]
    best = min(grid, key=lambda v: v["train_brier"]).copy()
    best["validation_brier"] = loss("validation", best["max_dark"], best["min_missing"])
    report = {"selected": best, "counts": {k: len(v) for k, v in grouped.items()},
              "distinct_histories": len(histories), "validation_official": loss("validation", -1, 1),
              "validation_always_posterior": loss("validation", 30, 1), "training_grid": grid}
    (HERE / "gate.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in report if k != "training_grid"}))


if __name__ == "__main__":
    main()
