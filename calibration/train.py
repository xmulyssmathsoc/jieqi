"""Fit a phase-dependent logistic utility to November search scores and game outcomes."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path


def indexed_outcomes(source):
    for archive in sorted(source.glob('*/games.jsonl.gz')):
        with gzip.open(archive, "rt") as stream:
            for line in stream:
                game = json.loads(line)
                for ply in range(len(game["moves"])):
                    if ply >= 4 and (ply + game["pair"]) % 3 == 0:
                        score = game["result"] if ply % 2 == 0 else 1 - game["result"]
                        yield score, int(game["seed"]) % 5 != 0


def loss(rows, scale):
    # Bernoulli cross entropy accepts a half-point label for a draw.
    summation = 0.0
    for cp, result in rows:
        z = cp / scale
        summation += max(z, 0) + math.log1p(math.exp(-abs(z))) - result*z
    return summation / len(rows)


def train(source, labels, output):
    outcomes = list(indexed_outcomes(source))
    bins = [[] for _ in range(6)]
    for line in labels.open():
        row = json.loads(line)
        if row['type'] == 'cp':
            n = row['fen'].partition(' ')[0].lower().count('x')
            result, training = outcomes[row['i']]
            bins[min(n // 5, 5)].append((row['score'], result, training))
    fitted = []
    for i, rows in enumerate(bins):
        train_rows = [(s,r) for s,r,t in rows if t]
        test = [(s,r) for s,r,t in rows if not t]
        scale = min(range(100,1001,5),key=lambda k:loss(train_rows,k))
        fitted.append(dict(min_dark=i*5, scale=scale, train=len(train_rows), validation=len(test),
                           validation_loss=loss(test,scale), official_loss=loss(test,430)))
    output.write_text(json.dumps(dict(bins=fitted,labels_sha256=hashlib.sha256(labels.read_bytes()).hexdigest(),
                                      labels=len(outcomes)),indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("games",type=Path)
    parser.add_argument("labels",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    train(args.games,args.labels,args.output)
