"""Fit two quantized NNUE head layers to long-clock experts at the original search scale."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from expectation import Hnn, forward, search_probability


def arrays(tail):
    bias = tail[:128].view("<i4").copy()
    w = tail[128:1152].view("i1").reshape(8, 32, 4).transpose(1, 0, 2).reshape(32, 32).copy()
    fb = int(tail[1152:1156].view("<i4")[0])
    fw = tail[1156:].view("i1").copy()
    return bias, w, fb, fw


def packed(b, w, f, v):
    return np.frombuffer(b.astype("<i4").tobytes() + w.astype("i1").reshape(32, 8, 4).transpose(1, 0, 2).tobytes()
                         + np.array([f], dtype="<i4").tobytes() + v.astype("i1").tobytes(), dtype="u1")


def features(h, tail):
    b, w, _, fw = arrays(tail)
    c = np.clip(h[:, :15].astype("i8"), -32768, 32767)
    a = np.zeros((len(h), 32), dtype="i4")
    a[:, :15] = np.minimum((c*c) >> 19, 127)
    a[:, 15:30] = np.clip(h[:, :15] >> 6, 0, 127)
    z = a @ w.astype("i4").T + b
    head = np.clip(z >> 6, 0, 127)
    # Away from clipping boundaries each output changes by final_weight / 64
    # per unit of second-layer preactivation. The two padding inputs stay zero.
    active = ((z > 0) & (z < 8128)).astype("f4") * (fw.astype("f4") / 64)
    a = np.column_stack((a[:, :30], np.full(len(a), 64, dtype="i4"))).astype("f4")
    jac = (active[:, :, None] * a[:, None, :]).reshape(len(h), -1)
    return np.column_stack((jac, head.astype("f4"), np.full(len(h), 32, dtype="f4")))


def apply_step(tail, adjustment, shrink):
    bias, w, fb, fw = arrays(tail)
    u = adjustment * shrink
    layer = u[:32*31].reshape(32, 31)
    w[:, :30] = np.clip(np.rint(w[:, :30] + layer[:, :30]), -128, 127)
    bias = np.rint(bias.astype("f8") + 64 * layer[:, 30]).astype("i4")
    fw = np.clip(np.rint(fw + u[-33:-1]), -128, 127)
    return packed(bias, w, round(fb + 32*u[-1]), fw)


def fit_stack(tail, h, m, target, train, prior):
    if train.sum() < 256:
        return np.zeros(32*31+33)
    static = m[:, 1]
    prob = search_probability(static)
    # The external engines use different centipawn units. Remove the nuisance
    # phase intercept and slope before changing how the NNUE ranks positions.
    local_slope = prob * (1-prob)
    nuisance = np.column_stack((local_slope, local_slope * np.clip(static / 430, -6, 6)))
    nu_tr = nuisance[train]
    err = np.clip(target - prob, -0.35, 0.35)
    remove = np.linalg.solve(nu_tr.T @ nu_tr + np.eye(2) * 5, nu_tr.T @ err[train])
    err = err - nuisance @ remove
    factor = (935 + m[:,4]*93//5116)/1024 * (218-np.minimum(m[:,5],120))/176 / 16
    j = features(h[train], tail)
    j *= (local_slope[train] * factor[train] / 430).astype("f4")[:, None]
    gram = j.T @ j
    rhs = j.T @ err[train].astype("f4")
    # Small material groups receive stronger regularization because their
    # nonlinear 32-channel features use independently trained bases.
    gram.flat[::len(gram)+1] += prior * (1 + 1500 / train.sum())
    return np.linalg.solve(gram, rhs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("teacher", "profile", "network"):
        p.add_argument(name, type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--labels", type=Path)
    args = p.parse_args()
    net = Hnn(args.teacher)
    if args.labels:
        with gzip.open(args.labels,"rt") as f:
            rows = [json.loads(z) for z in f]
        ids = np.array([r["i"] for r in rows])
        target = search_probability(np.array([r["score"] for r in rows]))
        with np.load(args.data) as d:
            m, h, bucket, train = [d[k][ids] for k in ("meta", "y", "bucket", "train")]
        internal = train & ((ids // 512) % 4 == 0)
        tr = train & ~internal
        base = search_probability(m[:,1])
        def score(params, mask):
            pred = np.empty(int(mask.sum()))
            local_ids = np.flatnonzero(mask)
            for b in np.unique(bucket[mask]):
                ix = local_ids[bucket[local_ids] == b]
                pred[bucket[local_ids] == b], _ = forward(h[ix], params[b], m[ix])
            return float(np.mean((search_probability(pred) - target[mask])**2))
        def fit(mask, penalty):
            fitted = []
            for b, tail in enumerate(net.tails):
                ix = bucket == b
                fitted.append(fit_stack(tail, h[ix], m[ix], target[ix], mask[ix], penalty))
            return fitted
        def generate(steps, shrink):
            return [apply_step(t, s, shrink) for t, s in zip(net.tails, steps)]
        trials = []
        for penalty in (0.0001, 0.001, 0.01):
            steps = fit(tr, penalty)
            for shrink in (0, 0.25, 0.5, 1):
                tails = generate(steps, shrink)
                trials.append(dict(penalty=penalty, shrink=shrink, inner_mse=score(tails, internal)))
        picked = min(trials, key=lambda e:e["inner_mse"])
        tails = generate(fit(train, picked["penalty"]), picked["shrink"])
        report = dict(teacher_sha256=hashlib.sha256(args.teacher.read_bytes()).hexdigest(),
                      labels_sha256=hashlib.sha256(args.labels.read_bytes()).hexdigest(),
                      train_positions=int(train.sum()), validation_positions=int((~train).sum()),
                      fit="one Gauss-Newton step with a ridge prior, preserving search-score phase calibration",
                      picked=picked, trials=trials, base_train_mse=float(((base[train]-target[train])**2).mean()),
                      base_validation_mse=float(((base[~train]-target[~train])**2).mean()),
                      train_mse=score(tails,train), validation_mse=score(tails,~train),
                      heads_hex=[t.tobytes().hex() for t in tails])
        args.profile.write_text(json.dumps(report, separators=(",", ":"))+"\n")
    else:
        report = json.loads(args.profile.read_text())
    net.tails = [np.frombuffer(bytes.fromhex(s), dtype="u1") for s in report["heads_hex"]]
    if len(net.tails) != 16 or any(len(t) != 1188 for t in net.tails):
        raise ValueError("Unexpected quantized head size")
    raw = net.materialize({"pairs":list(range(384)), "threats":True})
    args.network.parent.mkdir(exist_ok=True, parents=True)
    args.network.write_bytes(raw)
    print(report["picked"],report["base_validation_mse"],report["validation_mse"],hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
