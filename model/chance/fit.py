#!/usr/bin/env python3
"""Calibrate expected-score curves from November AB searches and observed long-clock results."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def metadata(games):
    for event_id, path in enumerate(sorted(games.glob('*/games.jsonl.gz'))):
        for line in gzip.open(path, 'rt'):
            game = json.loads(line)
            for ply in range(4, len(game['moves'])):
                if (ply + game['pair']) % 3 == 0:
                    side = ply % 2
                    score = 1-game['result'] if side else game['result']
                    expert = game['black' if side else 'red'] == 'jqe'
                    yield event_id, 1 if expert else -1, score, int(game['seed']) % 5 != 0


def calibrate(games, labels):
    # The signed engine-pair intercept absorbs consistent differences in playing strength.
    meta = list(metadata(games))
    rows = []
    for filename in labels:
        with filename.open() as stream:
            for line in stream:
                r = json.loads(line)
                if r['type'] == 'cp' and abs(r['score']) < 5000:
                    board = r['fen'].split(' ')[0]
                    dark = board.count('x') + board.count('X')
                    rows.append((*meta[r['i']], dark, r['score']))
    event, side, result, train, dark, cp = np.asarray(rows).T
    train = train.astype(bool)
    event = event.astype(int)
    bands = np.minimum((dark // 5).astype(int), 5)
    def terms(theta, indices, fixed=False):
        slopes = np.full(6, 1/430.) if fixed else np.exp(-theta[:6])
        z = cp[indices]*slopes[bands[indices]] + theta[6:][event[indices]]*side[indices]
        return np.logaddexp(0, z)-result[indices]*z
    def objective(theta, fixed=False):
        # Adjacent phase bins share information near their boundaries.
        return terms(theta, train, fixed).sum() + 8*np.sum(np.diff(theta[:6])**2) + 2*np.sum(theta[6:]**2)
    start = np.r_[np.full(6, np.log(430.)), np.zeros(6)]
    bounds = [(np.log(100), np.log(1000))]*6 + [(-4, 4)]*6
    tuned = minimize(objective, start, bounds=bounds, method='L-BFGS-B')
    control = minimize(lambda theta: objective(theta,True), start, bounds=bounds, method='L-BFGS-B')
    if not tuned.success or not control.success:
        raise RuntimeError((tuned.message,control.message))
    held = ~train
    return {'dark_cutoffs': [4,9,14,19,24,30],
            'chance_k': np.rint(np.exp(tuned.x[:6])).astype(int).tolist(),
            'training': int(train.sum()), 'validation': int(held.sum()),
            'training_per_band': np.bincount(bands[train],minlength=6).tolist(),
            'validation_nll': float(terms(tuned.x,held).mean()),
            'validation_nll_constant_430': float(terms(control.x,held,True).mean()),
            'opponent_logit_nuisance': tuned.x[6:].tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--games',type=Path,required=True)
    parser.add_argument('--labels',type=Path,required=True,nargs='+')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    report=calibrate(args.games,args.labels)
    args.out.write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    main()
