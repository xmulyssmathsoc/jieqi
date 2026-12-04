#!/usr/bin/env python3
"""Fit a conditional move-ordering policy to the long-clock jqe's quiet moves."""
import argparse
import functools
import gzip
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'arena' / 'referee'))
from jieqi.native import NativeRules
from jieqi.setup import Color, square

sys.path.insert(0, str(ROOT / 'model'))
from train import PIECES, SOURCES, START

# Two folded piece-square tables, displacement including direction of travel and one
# type prior. The last feature rewards moving toward the centre relative to the origin.
DIMS = 400 + 400 + 8 * 19 * 9 + 8 + 8 * 9


@functools.lru_cache(maxsize=None)
def features(kind, src, dst):
    r0, f0 = divmod(src, 9)
    r1, f1 = divmod(dst, 9)
    file0, file1 = min(f0, 8-f0), min(f1, 8-f1)
    return (kind * 50 + r0*5 + file0, 400 + kind*50 + r1*5 + file1,
            800 + (kind*19 + r1-r0 + 9)*9 + abs(f0-f1),
            2168 + kind, 2176 + kind*9 + file1-file0 + 4)


@functools.lru_cache(maxsize=None)
def feature_move(mover, move):
    src, dst = square(move[:2]), square(move[2:])
    if mover.islower():
        src, dst = (9-src//9)*9 + src%9, (9-dst//9)*9 + dst%9
    return features(PIECES.index(mover.upper()), src, dst)


def examples(game, rules):
    board = list(START)
    for ply, event in enumerate(game['moves']):
        side = Color.RED if ply % 2 == 0 else Color.BLACK
        src, dst = square(event['m'][:2]), square(event['m'][2:])
        own = board[src]
        if (game[side.value] == 'jqe' and board[dst] == '.' and
                (ply // 2 + game['pair']) % 2 == 0):
            quiets = [m for m in rules.legal_moves(''.join(board), side) if board[square(m[2:])] == '.']
            if len(quiets) >= 2:
                moves = [feature_move(board[square(m[:2])], m) for m in quiets]
                yield moves, quiets.index(event['m'])
        if event['r']:
            own = event['r'].upper() if side == Color.RED else event['r'].lower()
        board[src], board[dst] = '.', own


class Samples:
    def __init__(self, records):
        moves, offsets, labels = [], [], []
        for group, label in records:
            labels.append(len(moves) + label)
            offsets.append(len(moves))
            moves.extend(group)
        self.ids = np.asarray(moves, dtype=np.int32)
        self.offsets = np.asarray(offsets)
        self.labels = np.asarray(labels)
        self.group = np.repeat(np.arange(len(labels)), np.diff(offsets + [len(moves)]))

    def probabilities(self, theta):
        z = theta[self.ids].sum(axis=1)
        z -= np.maximum.reduceat(z, self.offsets)[self.group]
        exp = np.exp(z)
        return exp / np.add.reduceat(exp, self.offsets)[self.group]

    def metrics(self, theta):
        p = self.probabilities(theta)
        best = np.maximum.reduceat(p, self.offsets)
        return {'positions': len(self.labels), 'choices': len(self.ids),
                'nll': float(-np.log(p[self.labels]).mean()),
                'top1_including_ties': float(np.mean(p[self.labels] == best))}

    def objective(self, theta):
        p = self.probabilities(theta)
        loss = -np.log(p[self.labels]).sum()
        p[self.labels] -= 1
        grad = np.zeros(DIMS)
        for col in self.ids.T:
            grad += np.bincount(col, p, minlength=DIMS)
        penalty = 2.5
        return loss + penalty * theta.dot(theta), grad + 2 * penalty * theta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--games', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    rules = NativeRules(ROOT / 'arena' / 'build' / 'libjieqi_rules.so')
    records = [[], []]
    for source in SOURCES:
        for line in gzip.open(args.games / source / 'games.jsonl.gz', 'rt'):
            game = json.loads(line)
            records[int(int(game['seed']) % 5 == 0)].extend(examples(game, rules))
    train, test = (Samples(r) for r in records)
    del records
    out = minimize(train.objective, np.zeros(DIMS), method='L-BFGS-B', jac=True,
                   options={'maxiter': 180, 'ftol': 2e-8})
    if not out.success:
        raise RuntimeError(out.message)
    weights = np.rint(256 * out.x).astype(int)
    metrics = test.metrics(weights / 256)
    metrics['uniform_nll'] = test.metrics(np.zeros(DIMS))['nll']
    print(metrics)
    args.out.write_text(json.dumps(dict(format=1, scale=256, weights=weights.tolist(),
        train_positions=len(train.labels), validation=metrics), separators=(',', ':')) + '\n')


if __name__ == '__main__':
    main()
