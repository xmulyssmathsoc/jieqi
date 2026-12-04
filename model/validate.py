#!/usr/bin/env python3
"""Run the real inference path on the held-out deals for both networks."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

from train import SOURCES, engine_scores, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--games', type=Path, required=True)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    a = parser.parse_args()
    holdout, calibration = [], [[], []]
    unique = set()
    for source in SOURCES:
        for line in gzip.open(a.games / source / 'games.jsonl.gz', 'rt'):
            game = json.loads(line)
            valid = int(game['seed']) % 5 == 0
            for fen, _, score, result, dark in samples(game):
                if valid:
                    holdout.append((fen, score, result, dark))
                    unique.add(game['seed'])
                else:
                    calibration[int(dark)].append((score, result))
    baseline = np.array(engine_scores(a.engine, a.base, [row[0] for row in holdout]))
    fitted = np.array(engine_scores(a.engine, a.model, [row[0] for row in holdout]))
    metrics = []
    weights = json.loads(Path(__file__).with_name('residual.json').read_text())
    for phase in (False, True):
        mask = np.array([r[3] == phase for r in holdout])
        c, w = np.array(calibration[int(phase)]).T
        def loss(scale):
            z = c / scale
            return (np.logaddexp(0.0, z) - w * z).mean()
        teacher_scale = minimize_scalar(loss, bounds=(80, 1500), method='bounded').x
        target = np.array([0.8 * expit(s / teacher_scale) + 0.2 * r for _, s, r, _ in holdout])[mask]
        base_scale = weights['validation'][int(phase)]['fitted_cp_scale']
        def brier(logits):
            return float(np.mean((expit(logits[mask] / base_scale) - target)**2))
        metrics.append(dict(dark=bool(phase), positions=int(mask.sum()), base=brier(baseline),
                            residual=brier(fitted), changed=int(sum(baseline[mask] != fitted[mask]))))
    report = dict(model_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),
                  base_sha256=hashlib.sha256(a.base.read_bytes()).hexdigest(),
                  engine_sha256=hashlib.sha256(a.engine.read_bytes()).hexdigest(),
                  held_out_unique_deals=len(unique), metrics=metrics)
    a.out.write_text(json.dumps(report, indent=2) + '\n')
    print(report)


if __name__ == '__main__':
    main()
