"""Verify the expanded evaluator against the integer training forward-pass on labeled real positions."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from expectation import Hnn, forward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("extractor", "teacher", "student", "profile", "data", "activations", "labels", "out"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    net = Hnn(a.teacher)
    p = json.loads(a.profile.read_text())
    labels = [json.loads(line) for line in a.labels.read_text().splitlines()]
    ids = [r["i"] for r in labels]
    fens = ("\n".join(r["fen"] for r in labels) + "\n").encode()
    out = subprocess.run([a.extractor, a.student], input=fens, stdout=subprocess.PIPE, check=True).stdout
    native = np.frombuffer(out, dtype=np.dtype([("meta", "<i4", (6,)), ("x", "u1", (896,))]))
    keep = np.asarray(p["append_pairs"])
    cols = np.r_[keep, 384 + keep]
    with np.load(a.data) as data:
        src, h, meta, b = [data[k][ids] for k in ("x", "y", "meta", "bucket")]
    expected = np.load(a.activations, mmap_mode="r")[ids][:, cols]
    transmitted = np.column_stack((native["x"][:, 384:448], native["x"][:, 832:896]))
    if not np.array_equal(expected, transmitted):
        raise ValueError("Appended projected features differ from training activations")
    core = np.column_stack((native["x"][:, :384], native["x"][:, 448:832]))
    if not np.array_equal(core, src):
        raise ValueError("Original teacher features changed during expansion")
    diff = expected.astype("i4") - src[:, cols].astype("i4")
    h[:, 15] += (diff * np.asarray(p["weights"])[b]).sum(axis=1).astype("i4")
    val = np.zeros(len(ids), dtype="i4")
    for bucket in np.unique(b):
        ix = b == bucket
        val[ix], _ = forward(h[ix], net.tails[bucket], meta[ix])
    error = np.max(np.abs(native["meta"][:, 1] - val))
    if error:
        raise ValueError(f"Native evaluator differed by {error}")
    report = dict(positions=len(ids), native_all_896_input_features_exact=True,
                  native_static_values_exact=True, maximum_difference=int(error))
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
