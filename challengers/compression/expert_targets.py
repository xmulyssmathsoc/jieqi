"""Combine long-clock public expert evaluations with the observed outcome on the same data split."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("games", "data", "labels", "report"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with np.load(args.data) as d:
        is_train = d["train"]
        dark = d["bucket"] >= 8
    rows = []
    i = 0
    hashes = {}
    for f in sorted(args.games.glob("*/games.jsonl.gz")):
        hashes[f.parent.name] = hashlib.sha256(f.read_bytes()).hexdigest()
        expert = f.parent.name.startswith("f60t8-")
        for line in gzip.open(f, "rt"):
            g = json.loads(line)
            for ply, event in enumerate(g["moves"]):
                if ply < 4 or (ply + g["pair"]) % 3:
                    continue
                train = int(g["seed"]) % 5 != 0
                if train != is_train[i]:
                    raise ValueError("Public games are out of order relative to native features")
                if expert and event["s"] is not None:
                    stm = g["black" if ply % 2 else "red"]
                    outcome = 1 - g["result"] if ply % 2 else g["result"]
                    rows.append((i, stm, int(event["s"]), outcome))
                i += 1
    if i != len(is_train):
        raise ValueError("Unexpected number of sampled public positions")
    ids, players, score, result = map(np.asarray, zip(*rows))
    output = np.zeros(len(ids))
    metrics = []
    for player in np.unique(players):
        for phase in (False, True):
            sel = (players == player) & (dark[ids] == phase)
            tr = sel & is_train[ids]
            raw = np.clip(score[tr], -32000, 32000)
            def loss(scale):
                logits = raw / scale
                return np.mean(np.logaddexp(0, logits) - result[tr] * logits)
            scale = minimize_scalar(loss, bounds=(50, 2000), method="bounded").x
            # Each board gets the visible player's searched score. Terminal outcomes
            # receive low weight because hidden reveals inject variance within the game.
            prob = 0.90 * expit(np.clip(score[sel], -32000, 32000) / scale) + 0.10 * result[sel]
            prob = np.clip(prob, 0.0001, 0.9999)
            output[sel] = np.rint(430 * np.log(prob / (1 - prob)))
            metrics.append(dict(player=str(player), dark=phase, training_rows=int(tr.sum()),
                                validation_rows=int((sel & ~is_train[ids]).sum()), fitted_scale=float(scale)))
    with args.labels.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as writer:
        for idx, target in zip(ids, output):
            writer.write((json.dumps(dict(i=int(idx), score=int(target), type="cp"),
                                     separators=(",", ":")) + "\n").encode())
    args.report.write_text(json.dumps(dict(rows=len(ids), sources=hashes, per_player=metrics),
                                        indent=2) + "\n")


if __name__ == "__main__":
    main()
