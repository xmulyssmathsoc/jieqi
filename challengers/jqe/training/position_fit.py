"""Refit JQE's native piece-square and hidden-pool column on deal-disjoint teacher data."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import expit

from data import extract
from qat import KEYS, MIX, rates
from train import Jqn, search_cp

HERE = Path(__file__).resolve().parent
GRID = 200 / 254


def digest(data):
    return hashlib.sha256(data).hexdigest()


def features(folder):
    manifest = json.loads((folder / 'manifest.json').read_text())
    blocks = []
    for block in manifest['blocks']:
        compressed = (folder / block['file']).read_bytes()
        if digest(compressed) != block['sha256']:
            raise ValueError('Unexpected compressed feature IDs')
        raw = subprocess.check_output(['zstd', '-dqc'], input=compressed)
        rows = np.frombuffer(raw, dtype='<i2').reshape(2, 62, block['rows']).transpose(2, 0, 1)
        if digest(rows.tobytes()) != block['raw_sha256']:
            raise ValueError('Unexpected native feature IDs')
        blocks.append(rows)
    ids = np.concatenate(blocks)
    if list(ids.shape) != manifest['shape'] or digest(ids.tobytes()) != manifest['sha256']:
        raise ValueError('Incomplete features')
    return ids


def matrix(ids, mapping):
    flat = ids.reshape(len(ids), -1)
    valid = flat >= 0
    indptr = np.r_[0, np.cumsum(valid.sum(axis=1), dtype='i4')]
    signs = np.broadcast_to(np.repeat([1., -1.], 62).astype('f4'), flat.shape)
    out = csr_matrix((signs[valid], mapping[flat[valid]], indptr), shape=(len(flat), int(mapping.max()) + 1))
    out.sum_duplicates()
    out.eliminate_zeros()
    return out


def column(net):
    return np.frombuffer(net.raw, dtype='<f4', count=1470 * 257, offset=28).reshape(1470, 257)[:, 256]


def quantized(x):
    z = x * 254
    return (np.sign(z) * np.floor(np.abs(z) + 0.5)).astype('i4')


def mirror_mapping():
    # Tie left/right files. The incidence matrix already carries both perspectives' signs.
    ix = np.arange(1470)
    board = ix[:1440]
    ix[:1440] = (board // 9) * 5 + np.minimum(board % 9, 8 - board % 9)
    ix[1440:] = np.arange(800, 830)
    return ix


def fit(a, base_score, sets, fold, regularization):
    bary = np.zeros(len(base_score))
    weight = np.zeros_like(bary)
    for k, mix in zip(KEYS, MIX):
        rows = sets[k][sets[k]['fold'] <= fold]
        np.add.at(weight, rows['i'], mix / len(rows))
        np.add.at(bary, rows['i'], mix * rows['y'] / len(rows))
    keep = weight > 0
    x = a[keep].astype('f8')
    xt = x.transpose().tocsr()
    offset = base_score[keep] / 430
    w = weight[keep]
    target = bary[keep] / w

    def objective(par):
        value = expit(offset + x @ par)
        error = value - target
        loss = np.dot(w, error**2) + regularization * np.dot(par, par)
        grad = xt @ (2 * w * error * value * (1 - value)) + (2 * regularization) * par
        return loss, grad

    result = minimize(objective, np.zeros(a.shape[1]), jac=True, method='L-BFGS-B',
                      options={'maxiter': 110, 'ftol': 1e-12, 'gtol': 5e-8})
    return result.x * 430, int(result.nit)


def materialize(net, diff):
    data = bytearray(net.raw)
    col = np.frombuffer(data, dtype='<f4', count=1470 * 257, offset=28).reshape(1470, 257)[:, 256]
    active = diff != 0
    col[active] = (quantized(col[active]) + diff[active]) / 254
    return bytes(data)


def train(args, net):
    archive = HERE / 'data'
    fens = gzip.open(archive / 'fens.txt.gz', 'rb').read()
    native = extract(args.extractor, args.base, fens)
    ids = features(archive / 'psqt')
    signed = matrix(ids, np.arange(1470))
    if np.max(np.abs(signed @ quantized(column(net)) / 508 - native[:, 16])) > 4e-6:
        raise ValueError('Piece and urn IDs failed native PSQT consistency')
    mapping = mirror_mapping()
    x = matrix(ids, mapping)
    score = native[:, 17].astype('f8')
    with np.load(archive / 'targets.npz') as d:
        sets = {k: d[k] for k in d}
    with np.load(archive / 'dense-teacher.npz') as d:
        p = expit(d['cp'].astype('f4') / 430)
        sets['dense'] = np.rec.fromarrays((np.arange(len(p)), p, d['fold']), names='i,y,fold')
    trials = []

    def trial(delta, ridge, shrink, iterations):
        dq = np.rint(shrink * delta / GRID).astype('i4')
        report = rates(score + (x @ dq) * GRID, sets, 1)
        objective = float(sum(mix * report[k]['mse'] for k, mix in zip(KEYS, MIX)))
        trials.append(dict(ridge=ridge, shrink=shrink, iterations=iterations, weighted_mse=objective, metrics=report))

    trial(np.zeros(x.shape[1]), 0.0, 0., 0)
    for ridge in (0.00015, 0.0006, 0.0024):
        delta, iterations = fit(x, score, sets, 0, ridge)
        for shrink in (0.5, 1.):
            trial(delta, ridge, shrink, iterations)
    selected = min(trials, key=lambda a: a['weighted_mse'])
    if selected['shrink']:
        delta, _ = fit(x, score, sets, 1, selected['ridge'])
        dq = np.rint(selected['shrink'] * delta[mapping] / GRID).astype('i4')
    else:
        dq = np.zeros(1470, dtype='i4')
    payload = materialize(net, dq)
    args.out.write_bytes(payload)
    n = extract(args.extractor, args.out, fens)
    expected_psqt = (signed @ (quantized(column(net)) + dq)) / 508
    psqt_error = float(np.max(np.abs(expected_psqt - n[:, 16])))
    err = float(np.max(np.abs(search_cp(n, net.params) - n[:, 17])))
    if psqt_error > 4e-6 or err > 1 or not np.array_equal(native[:, :16], n[:, :16]):
        raise ValueError(f'Native JQE PSQT error {psqt_error}, forward error {err} cp')
    profile = dict(format=1, base_sha256=net.sha, model_sha256=digest(payload), delta_quantized=dq.tolist(),
                   native_positions=len(n), max_prediction_error_cp=err, max_psqt_error=psqt_error,
                   trials=trials, selected=selected,
                   parent_held=rates(score, sets, 2), trained_held=rates(n[:, 17], sets, 2))
    args.profile.write_text(json.dumps(profile, indent=2) + '\n')
    print(profile['model_sha256'], selected['ridge'], selected['shrink'])
    print({k: (profile['parent_held'][k]['mse'], profile['trained_held'][k]['mse']) for k in KEYS})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('base', 'profile', 'out'):
        p.add_argument(k, type=Path)
    p.add_argument('--extractor', type=Path)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    net = Jqn(args.base)
    if args.extractor:
        train(args, net)
    else:
        m = json.loads(args.profile.read_text())
        data = materialize(net, np.asarray(m['delta_quantized']))
        if m['base_sha256'] != net.sha or m['model_sha256'] != digest(data):
            raise ValueError('Unexpected model checksum')
        args.out.write_bytes(data)
        print(digest(data))


if __name__ == '__main__':
    main()
