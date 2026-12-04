#!/usr/bin/env python3
"""Fit a symmetry-tied residual piece-square evaluator to public long-clock games."""
import argparse
import gzip
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.sparse import csr_matrix

PIECES = 'KRNBACPX'
MATERIAL = dict(zip('RNBACP', (943, 438, 168, 190, 491, 101)))
START = 'XXXXKXXXX.........' + '.X.....X.' + 'X.X.X.X.X' + '.' * 18 + 'x.x.x.x.x' + '.x.....x.' + '.........' + 'xxxxkxxxx'
NFEATURE = len(PIECES) * 50
SQUARE = {f'{chr(97 + f)}{r}': 9 * r + f for f in range(9) for r in range(10)}
RUN = re.compile(r'\.+')
SOURCES = ('f60t8-v015g-abjchess', 'f60t8-v015g-mistboard',
           'f60t8-v015g-pikaenh', 'f60t8-v015g-pikafish-old')


def features(board, side):
    result = []
    for i, ch in enumerate(board):
        if ch == '.':
            continue
        black = ch.islower()
        rank, file = divmod(i, 9)
        row = 9 - rank if black else rank
        col = min(file, 8 - file)
        index = PIECES.index(ch.upper()) * 50 + row * 5 + col
        result.append((index, 1 if black == side else -1))
    return result


def samples(game):
    board = list(START)
    if len(board) != 90:
        raise ValueError('invalid start position')
    pools = [dict.fromkeys('RNBACPrnbacp', 2) for _ in range(2)]
    for pool in pools:
        pool['P'] = pool['p'] = 5
    clock = 0
    for ply, event in enumerate(game['moves']):
        side = ply % 2
        src, dst = SQUARE[event['m'][:2]], SQUARE[event['m'][2:]]
        pc, victim = board[src], board[dst]
        # Teach a static evaluator from quiet positions searched by jqe.
        # One example per four plies, alternating which colour is sampled across games.
        player = game['black' if side else 'red']
        if (player == 'jqe' and ply >= 4 and
                ((ply // 2 + game['pair']) % 2 == 0) and victim == '.' and
                event.get('s') is not None and abs(event['s']) < 1800):
            ranks = [''.join(board[i:i+9]) for i in range(81, -1, -9)]
            fenboard = RUN.sub(lambda m: str(len(m.group(0))), '/'.join(ranks))
            inventory = ''.join(f'{ch}{n}' for ch, n in pools[side].items() if n)
            fen = f"{fenboard} {'b' if side else 'w'} {inventory or '-'} {clock} {1 + ply // 2}"
            material = sum(n * MATERIAL[ch.upper()] for ch, n in pools[side].items())
            material += sum(MATERIAL[ch.upper()] for ch in board if ch.upper() in 'RNBAC')
            factor = ((935 + material * 93 // 5116) / 1024) * ((218 - min(clock, 120)) / 176)
            weighted = [(idx, value * factor) for idx, value in features(board, side)]
            yield fen, weighted, event['s'], (1 - game['result'] if side else game['result']), ('X' in board or 'x' in board)
        if event['r']:
            assert pc.upper() == 'X'
            pc = event['r'].lower() if side else event['r'].upper()
            for pool in pools:
                pool[pc] -= 1
        if victim.upper() == 'X':
            observed = event['c'].upper() if side else event['c'].lower()
            pools[side][observed] -= 1
        clock = 0 if victim != '.' else clock + 1
        board[dst], board[src] = pc, '.'


def engine_scores(engine, net, fens):
    commands = [f'setoption name EvalFile value {net.resolve()}', 'isready']
    for fen in fens:
        commands.extend(('position fen ' + fen, 'eval'))
    commands.append('quit')
    run = subprocess.run([engine.resolve()], input='\n'.join(commands) + '\n',
                         text=True, capture_output=True, check=True)
    errors = [line for line in run.stdout.splitlines() if 'error' in line.lower()
              or 'invalid' in line.lower() or 'failed' in line.lower()]
    if errors:
        raise RuntimeError(errors[:3])
    if 'EvalFile loaded' not in run.stdout:
        raise RuntimeError('could not verify neural network load')
    scores = [int(line.split()[-1]) for line in run.stdout.splitlines() if line.startswith('classical ')]
    if len(scores) != len(fens):
        raise RuntimeError(f'expected {len(fens)} scores, got {len(scores)}')
    return scores


def fit(x, base, y, train):
    # Logistic distillation. L2 limits drift in square types with sparse data.
    xtrain, btrain, ytrain = x[train], base[train], y[train]
    def objective(theta):
        residual = xtrain @ theta
        z = btrain + residual
        loss = np.sum(np.logaddexp(0, z) - ytrain * z)
        penalty = 24.0
        return loss + penalty * (theta @ theta), xtrain.T @ (expit(z)-ytrain) + 2 * penalty * theta
    fitted = minimize(objective, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B',
                      options={'maxiter': 160, 'ftol': 1e-11})
    if not fitted.success:
        raise RuntimeError(fitted.message)
    return fitted.x


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--games', type=Path, required=True, help='jqe results/formal directory')
    p.add_argument('--engine', type=Path, required=True)
    p.add_argument('--net', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    fens, labels, views, coords, values, idx = [], [], [], [], [], [0]
    files, games = {}, 0
    for source in SOURCES:
        path = args.games / source / 'games.jsonl.gz'
        files[source] = hashlib.sha256(path.read_bytes()).hexdigest()
        for line in gzip.open(path, 'rt'):
            game = json.loads(line)
            key = int(game['seed'])
            valid = key % 5 == 0
            games += 1
            for fen, feat, search, result, dark in samples(game):
                fens.append(fen)
                labels.append((search, result))
                views.append((valid, dark))
                for key, val in feat:
                    coords.append(key)
                    values.append(val)
                idx.append(len(coords))
    x = csr_matrix((values, coords, idx), shape=(len(fens), NFEATURE), dtype=float)
    raw = []
    for i in range(0, len(fens), 12000):
        raw.extend(engine_scores(args.engine, args.net, fens[i:i+12000]))
    cp = np.array(raw)
    search, result = np.array(labels).T
    valid, dark = np.array(views).T
    weights, metrics = [], []
    for phase in (False, True):
        train, test = (~valid) & (dark == phase), valid & (dark == phase)
        # Fit a calibration separately for jqe deep scores and Maskfish static eval.
        # The corrections alone are folded into the net; preserve its original scale.
        def calibrate(scores):
            a = scores[train]
            from scipy.optimize import minimize_scalar
            def loss(scale):
                z = a / scale
                return np.mean(np.logaddexp(0, z) - result[train] * z)
            return minimize_scalar(loss, bounds=(80, 1500), method='bounded').x
        scale = calibrate(cp)
        target = 0.8 * expit(search / calibrate(search)) + 0.2 * result
        theta = fit(x, cp / scale, target, train)
        # Clip to 75 cp per entry. A 50% interpolation caps distribution shift.
        w = np.rint(0.5 * np.clip(theta * scale, -75, 75)).astype(int)
        weights.append(w.tolist())
        shift = x @ w
        def brier(scores):
            return round(float(np.mean((expit(scores[test]/scale) - target[test])**2)), 8)
        metrics.append(dict(dark=bool(phase), train_positions=int(train.sum()),
                            validation_positions=int(test.sum()), fitted_cp_scale=float(scale),
                            base_brier=brier(cp), adjusted_brier=brier(cp + shift)))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(dict(format=1, pieces=PIECES, weights_cp=weights,
        data_commit='331a6e612a038c4a04cf980f7b9482910fd50078', files_sha256=files,
        games=games, base_net_sha256=hashlib.sha256(args.net.read_bytes()).hexdigest(),
        validation=metrics), indent=2)+'\n')
    print(json.dumps(metrics))


if __name__ == '__main__':
    main()
