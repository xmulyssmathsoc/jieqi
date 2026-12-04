"""Read/patch the quantized bypass neuron in each 768-wide AB HNN head."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import numpy as np

HEADER = (1, 768, 8670, 3, 16, 16, 16, 32)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def arrays(raw):
    if raw[:8] != b"JQHNNUE1" or struct.unpack_from("<8I", raw, 8) != HEADER:
        raise ValueError("expected raw full-width HNN network")
    _, w, nf, _, stacks, _, nout, _ = HEADER
    start = 40 + 2 * (w + nf * w) + 4 * (nf * stacks)
    stride = 4 * nout + w * nout + 128 + 1024 + 4 + 32
    for b in range(stacks):
        off = start + b * stride
        bias = np.frombuffer(raw, dtype="<i4", count=nout, offset=off)
        packed = np.frombuffer(raw, dtype="i1", count=w * nout, offset=off + 4 * nout)
        yield bias, packed.reshape(w // 4, nout, 4)


def materialize(parent, update, dest):
    raw = bytearray(parent.read_bytes())
    if update.get("schema") != 1 or sha(raw) != update["parent_sha256"]:
        raise ValueError("wrong parent for this head update")
    rows = np.asarray(update["rows"])
    offsets = np.asarray(update["bias"])
    if (rows.shape != (16, 768) or offsets.shape != (16,) or not np.issubdtype(rows.dtype, np.integer)
            or not np.issubdtype(offsets.dtype, np.integer) or rows.min() < -128 or rows.max() > 127
            or np.max(np.abs(offsets)) > np.iinfo(np.int32).max):
        raise ValueError("invalid head update")
    for i, (bias, matrix) in enumerate(arrays(raw)):
        matrix[:, 15, :] = rows[i].reshape(-1, 4)
        bias[15] = offsets[i]
    digest = sha(raw)
    if digest != update.get("network_sha256", digest):
        raise ValueError("restored network does not match expected hash")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
        f.write(raw)
        temp = f.name
    os.replace(temp, dest)
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(materialize(args.parent, json.loads(args.weights.read_text()), args.output))
