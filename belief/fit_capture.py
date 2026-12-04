"""Fit the signed correction for an unseen vs identity-conditioned blind capture."""
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import io
import json
from math import exp, log
from pathlib import Path
import random

from fit_gate import BASE, HERE, ROOT, evaluate


def examples():
    for f in sorted((ROOT / "tuning").glob("*/games.jsonl")):
        for line in f.open():
            row = json.loads(line)
            if row["result"] is None:
                continue
            history = [[], []]
            # Each observer's pool of the opponent's as-yet-unknown identities.
            pools = [Counter(R=2, C=2, P=5, A=2, B=2, N=2) for _ in range(2)]
            moves = row["moves"]
            for i, event in enumerate(moves):
                us = i % 2
                pub, pri = event["public"], event["capturer_only"]
                if pri and i + 1 < len(moves):
                    reply = moves[i + 1]["public"]
                    remaining = pools[us].copy()
                    if len(reply) == 5:
                        remaining[reply[-1].upper()] -= 1
                    if min(remaining.values()) < 0:
                        raise ValueError("inconsistent posterior")
                    target = row["result"] if us == 0 else 1 - row["result"]
                    views = [" ".join(history[us] + [pub, reply])]
                    counts = []
                    for kind, count in sorted(remaining.items()):
                        if count:
                            suffix = kind.lower() if us == 0 else kind
                            views.append(" ".join(history[us] + [pub + suffix, reply]))
                            counts.append(count)
                    split = "validation" if sha256(("capture-fit-split/" + row["seed"]).encode()).digest()[0] < 64 else "train"
                    yield dict(seed=row["seed"], split=split, views=views, counts=counts, target=target)
                if len(pub) == 5:
                    pools[1-us][pub[-1].upper()] -= 1
                if pri:
                    pools[us][pri.upper()] -= 1
                history[us].append(pub + pri)
                history[1-us].append(pub)


def probability(cp):
    return 1 / (1 + exp(-cp / 430))


def main():
    rows = list(examples())
    positions = sorted({v for r in rows for v in r["views"]})
    readings = evaluate(BASE, positions)
    for r in rows:
        r["scores"] = [readings[h] for h in r["views"]]
        r["opaque"] = r["scores"][0]
        p = sum(c * probability(v) for c, v in zip(r["counts"], r["scores"][1:])) / sum(r["counts"])
        p = max(1e-12, min(1 - 1e-12, p))
        r["conditioned"] = 430 * log(p / (1 - p))
    with (HERE / "capture-training.jsonl.gz").open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed, io.TextIOWrapper(compressed) as out:
        for r in rows:
            print(json.dumps(r, separators=(",", ":")), file=out)
    def loss(part, scale):
        data = [r for r in rows if r["split"] == part]
        return sum((probability(r["opaque"] + scale*(r["conditioned"] - r["opaque"])) - r["target"])**2
                   for r in data) / len(data)
    grid = [dict(scale=x, train_brier=loss("train", x)) for x in (0., .25, .5, .75, 1.)]
    best = min(grid, key=lambda d: d["train_brier"]).copy()
    best["validation_brier"] = loss("validation", best["scale"])
    differences = defaultdict(list)
    for r in rows:
        if r["split"] == "validation":
            a = probability(r["opaque"])
            b = probability(r["opaque"] + best["scale"] * (r["conditioned"] - r["opaque"]))
            differences[r["seed"]].append((b - r["target"])**2 - (a - r["target"])**2)
    clusters = [(sum(v), len(v)) for v in differences.values()]
    rng = random.Random(50505)
    trials = []
    for _ in range(5000):
        sample = rng.choices(clusters, k=len(clusters))
        trials.append(sum(v for v, _ in sample) / sum(n for _, n in sample))
    trials.sort()
    report = dict(selected=best, counts=dict(Counter(r["split"] for r in rows)), positions=len(positions),
                  validation_layouts=len(clusters), validation_opaque=loss("validation",0),
                  validation_conditioned=loss("validation",1), grid=grid,
                  validation_selected_minus_opaque_ci95=[trials[125],trials[4874]])
    (HERE / "capture-calibration.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
