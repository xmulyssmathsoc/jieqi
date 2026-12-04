"""Learn search corrections from a full-width evaluator's observed versus expected threats."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np

from mix_threats import search_probability
from student import Hnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "model" / "distill"))
from fit import forward


def materialize(net, profile, delta):
    keep = np.asarray(profile["append_pairs"])
    if keep.shape != (64,) or len(np.unique(keep)) != 64 or min(keep) < 0 or max(keep) >= 128:
        raise ValueError("Expected 64 distinct threat-bearing pairs")
    cols = np.r_[np.arange(384), keep, np.arange(384, 768), 384 + keep]
    ft = net.ft[:, cols].copy()
    ft[:8640, 384:448] = np.clip(ft[:8640, 384:448].astype("i4") + delta[:, keep], -32768, 32767)
    core = np.r_[np.arange(384), np.arange(448, 832)]
    extra = np.r_[np.arange(384, 448), np.arange(832, 896)]
    adjusted = np.r_[keep, 448 + keep]
    header = list(net.header)
    header[1] = 896
    blocks = [b"JQHNNUE1" + struct.pack("<8I", *header), net.ft_bias[cols].tobytes(),
              ft.tobytes(), net.psqt.tobytes()]
    coefs = np.asarray(profile["weights"], dtype="i4")
    for b in range(16):
        w = np.zeros((16, 896), dtype="i4")
        w[:, core] = net.heads[b]
        w[15, adjusted] -= coefs[b]
        w[15, extra] = coefs[b]
        if w.min() < -128 or w.max() > 127:
            raise ValueError("Quantized adjustment exceeds int8")
        blocks.extend([net.bias[b].tobytes(), w.reshape(16, 224, 4).transpose(1, 0, 2).astype("i1").tobytes(),
                       net.tails[b].tobytes()])
    blocks.append(net.threats)
    return b"".join(blocks)


def ridge(x, y, weights, penalty):
    a = x.T * weights
    gram = a @ x
    gram.flat[::len(gram)+1] += penalty
    return np.linalg.solve(gram, a @ y)


def learn(x, y, weight, split, bucket, penalty, fixed_pairs=None):
    warm = ridge(x[split], y[split], weight[split], penalty)
    if fixed_pairs is None:
        impact = x[split].std(axis=0) * warm
        keep = np.sort(np.argsort(-(impact[:128]**2 + impact[128:]**2), kind="stable")[:64])
    else:
        keep = fixed_pairs
    used = x[:, np.r_[keep, 128 + keep]]
    warm = ridge(used[split], y[split], weight[split], penalty)
    coefs = np.tile(warm, (16, 1))
    residual = y - used @ warm
    for b in range(16):
        local = split & (bucket == b)
        if local.sum() >= 64:
            coefs[b] += ridge(used[local], residual[local], weight[local], penalty * 2)
    return keep, coefs


def quantize(coefs, net, keep, shrink):
    old = net.heads[:, 15, :][:, np.r_[keep, 384 + keep]].astype("i4")
    return np.clip(np.rint(shrink * coefs), np.maximum(-128, old - 127),
                   np.minimum(127, old + 128)).astype("i4")


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("teacher", type=Path)
    ap.add_argument("delta", type=Path)
    ap.add_argument("profile", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--activation", type=Path)
    ap.add_argument("--labels", type=Path)
    args = ap.parse_args()
    net = Hnn(args.teacher)
    digest = hashlib.sha256(args.delta.read_bytes()).hexdigest()
    delta = np.load(args.delta)["delta"]
    if args.labels:
        rows = [json.loads(r) for r in args.labels.read_text().splitlines()]
        ix = np.asarray([r["i"] for r in rows])
        trg = np.asarray([r["score"] if r["type"] == "cp" else np.sign(r["score"]) * 32000 for r in rows])
        with np.load(args.data) as data:
            train, bucket, meta = data["train"][ix], data["bucket"][ix], data["meta"][ix]
            affine = data["y"][ix]
            first = np.r_[:128, 384:512]
            orig_x = data["x"][ix][:, first].astype("i4")
        pred_x = np.load(args.activation, mmap_mode="r")[ix][:, first].astype("i4")
        diff = pred_x - orig_x
        factor = (9600 / 8128 / 16) * (935 + meta[:, 4] * 93 // 5116) / 1024 * (218 - np.minimum(meta[:, 5], 120)) / 176
        x = diff * factor[:, None]
        static = meta[:, 1]
        y = np.clip(trg - static, -600, 600)
        target = search_probability(trg)
        p0 = search_probability(static)
        weight = (4 * p0 * (1-p0))**2
        internal = train & ((ix // 512) % 4 == 0)
        inner_train = train & ~internal
        base_mse = (p0 - target) ** 2

        def mse(keep, q, mask):
            new = affine.copy()
            new[:, 15] += np.sum(diff[:, np.r_[keep, 128 + keep]] * q[bucket], axis=1)
            pred = np.empty(len(rows))
            for b in range(16):
                local = bucket == b
                if local.any():
                    pred[local], _ = forward(new[local], net.tails[b], meta[local])
            return float(np.mean((search_probability(pred[mask]) - target[mask])**2))

        trials = []
        for penalty in (64, 512, 4096):
            keep, fitted = learn(x, y, weight, inner_train, bucket, penalty)
            for shrink in (0, 0.25, 0.5, 1):
                q = quantize(fitted, net, keep, shrink)
                trials.append(dict(penalty=penalty, shrink=shrink, inner_mse=mse(keep, q, internal)))
        choice = min(trials, key=lambda t: t["inner_mse"])
        keep, fitted = learn(x, y, weight, train, bucket, choice["penalty"])
        q = quantize(fitted, net, keep, choice["shrink"])
        profile = dict(version=1, append_pairs=keep.tolist(), weights=q.tolist(), choose=choice, trials=trials,
                       teacher_sha256=hashlib.sha256(args.teacher.read_bytes()).hexdigest(), delta_sha256=digest,
                       labels_sha256=hashlib.sha256(args.labels.read_bytes()).hexdigest(),
                       train_positions=int(train.sum()), validation_positions=int((~train).sum()),
                       training_mse=mse(keep, q, train), validation_mse=mse(keep, q, ~train),
                       base_training_mse=float(base_mse[train].mean()), base_validation_mse=float(base_mse[~train].mean()))
        args.profile.write_text(json.dumps(profile, separators=(",", ":")) + "\n")
    else:
        profile = json.loads(args.profile.read_text())
    if profile["delta_sha256"] != digest:
        raise ValueError("Threat projection hash mismatch")
    raw = materialize(net, profile, delta)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_bytes(raw)
    print(profile["choose"], profile["base_validation_mse"], profile["validation_mse"],
          hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    run()
