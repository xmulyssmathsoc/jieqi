"""Bake a fraction of the learned positional threat expectation into a full-width teacher."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np

from student import Hnn


def compose(base, net, delta, alpha):
    raw = bytearray(base)
    ft = np.ndarray(net.ft.shape, dtype="<i2", buffer=raw, offset=40 + 2 * net.width)
    ft[:8640, :128] = np.clip(ft[:8640, :128] + np.rint(alpha * delta), -32768, 32767)
    offset = len(raw) - len(net.threats)
    dimensions, lanes = struct.unpack_from("<2I", raw, offset + 8)
    threats = np.ndarray((dimensions, lanes), dtype="i1", buffer=raw, offset=offset + 24)
    threats[:] = np.clip(np.rint((1 - alpha) * threats.astype("f4")), -128, 127)
    return raw


def search_probability(cp):
    return 1 / (1 + np.exp(-np.clip(cp, -20000, 20000) / 430))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("base", type=Path)
    ap.add_argument("delta", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--alpha", type=float)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--extractor", type=Path)
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--report", type=Path)
    opt = ap.parse_args()
    net = Hnn(opt.base)
    base = opt.base.read_bytes()
    delta = np.load(opt.delta)["delta"]
    if delta.shape != (8640, 128):
        raise ValueError("Unsupported threat embedding shape")
    if opt.alpha is None:
        if not all([opt.data, opt.extractor, opt.labels, opt.report]):
            ap.error("A fit needs a dataset, extractor, labeled positions, and output report")
        labels = [json.loads(row) for row in opt.labels.read_text().splitlines()]
        train = np.load(opt.data)["train"][[r["i"] for r in labels]].astype(bool)
        target = np.asarray([r["score"] if r["type"] == "cp" else np.sign(r["score"]) * 32000
                             for r in labels])
        target = search_probability(target)
        fens = "\n".join(r["fen"] for r in labels).encode() + b"\n"
        summaries = []
        with tempfile.TemporaryDirectory() as cache:
            trial = Path(cache) / "trial.nnue"
            for alpha in (-0.5, -0.25, 0, 0.25, 0.5):
                trial.write_bytes(compose(base, net, delta, alpha))
                dump = subprocess.run([opt.extractor, trial], input=fens, check=True,
                                      stdout=subprocess.PIPE).stdout
                dtype = np.dtype([("m", "<i4", (6,)), ("x", "u1", (768,))])
                pred = np.frombuffer(dump, dtype=dtype)["m"][:, 1]
                if len(pred) != len(target):
                    raise ValueError("Extractor output size does not match labeled inputs")
                squared = (target - search_probability(pred)) ** 2
                summaries.append(dict(alpha=alpha, training_mse=float(np.mean(squared[train])),
                                      validation_mse=float(np.mean(squared[~train]))))
        opt.alpha = min(summaries, key=lambda s: s["training_mse"])["alpha"]
        report = dict(label_file_sha256=hashlib.sha256(opt.labels.read_bytes()).hexdigest(),
                      train_count=int(train.sum()), validation_count=int((~train).sum()),
                      teacher_sha256=hashlib.sha256(base).hexdigest(),
                      projection_sha256=hashlib.sha256(opt.delta.read_bytes()).hexdigest(),
                      units="squared error in expected score, logistic scale 430",
                      alpha=opt.alpha, grid=summaries)
        opt.report.write_text(json.dumps(report, indent=2) + "\n")
    raw = compose(base, net, delta, opt.alpha)
    opt.out.parent.mkdir(exist_ok=True, parents=True)
    opt.out.write_bytes(raw)
    print(opt.alpha, hashlib.sha256(raw).hexdigest(), opt.out)


if __name__ == "__main__":
    main()
