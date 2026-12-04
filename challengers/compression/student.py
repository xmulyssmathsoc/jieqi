"""Select complete NNUE product channels and materialize a quantized AB-compatible HNN.

Head arrays use [stack, output, input]. Indices in a profile denote paired
channels, not individual transformer lanes. The second transformer lane of
pair i is i + original_width / 2.
"""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

BASE_SHA = "26f4fc895f20f2fd76a0965118782298246fbe0ba70b996badb1b58cffeb6040"


class Hnn:
    def __init__(self, weights):
        raw = Path(weights).read_bytes()
        if hashlib.sha256(raw).hexdigest() != BASE_SHA:
            raise ValueError("Expected the original AB-JChess Nov 27 raw network")
        if raw[:8] != b"JQHNNUE1":
            raise ValueError("Unknown network header")
        self.header = struct.unpack_from("<8I", raw, 8)
        if self.header != (1, 768, 8670, 3, 16, 16, 16, 32):
            raise ValueError("Unsupported network dimensions")
        _, self.width, nfeat, _, _, nstack, nout, _ = self.header
        offset = 40

        def array(fmt, shape):
            nonlocal offset
            a = np.frombuffer(raw, dtype=fmt, count=int(np.prod(shape)), offset=offset).reshape(shape)
            offset += a.nbytes
            return a

        self.ft_bias = array("<i2", (self.width,))
        self.ft = array("<i2", (nfeat, self.width))
        self.psqt = array("<i4", (nfeat, 16))
        bias, heads, tails = [], [], []
        for _ in range(nstack):
            bias.append(array("<i4", (nout,)))
            w = array("i1", (self.width // 4, nout, 4))
            heads.append(w.transpose(1, 0, 2).reshape(nout, self.width))
            tails.append(array("u1", (128 + 1024 + 4 + 32,)))
        self.bias = np.stack(bias)
        self.heads = np.stack(heads)
        self.tails = tails
        if raw[offset:offset + 8] != b"JQT1THR1":
            raise ValueError("Threat trailer missing")
        self.threats = raw[offset:]

    def materialize(self, profile):
        keep = np.asarray(profile["pairs"])
        half = self.width // 2
        if keep.ndim != 1 or len(keep) % 64 or len(keep) < 64 or len(set(keep.tolist())) != len(keep):
            raise ValueError("Expected unique, complete pairs; width must be a multiple of 128")
        if keep.min() < 0 or keep.max() >= half or not np.issubdtype(keep.dtype, np.integer):
            raise ValueError("Bad pair index")
        if profile["threats"] and not np.array_equal(keep[:128], np.arange(128)):
            raise ValueError("The original threat trailer requires preserving and placing all its lanes first")
        cols = np.r_[keep, half + keep]
        width = len(cols)
        heads = np.asarray(profile.get("heads", self.heads[:, :, cols]))
        bias = np.asarray(profile.get("bias", self.bias))
        if heads.shape != (16, 16, width) or bias.shape != (16, 16):
            raise ValueError("Incorrect FC1 head dimensions")
        if heads.min() < -128 or heads.max() > 127 or not np.array_equal(heads, np.rint(heads)):
            raise ValueError("Expected quantized int8 FC1 values")
        if bias.min() < -2147483648 or bias.max() > 2147483647 or not np.array_equal(bias, np.rint(bias)):
            raise ValueError("Expected quantized int32 FC1 biases")
        header = list(self.header)
        header[1] = width
        output = [b"JQHNNUE1" + struct.pack("<8I", *header), self.ft_bias[cols].tobytes(),
                  self.ft[:, cols].tobytes(), self.psqt.tobytes()]
        for stack in range(16):
            packed = heads[stack].reshape(16, width // 4, 4).transpose(1, 0, 2)
            output.extend((bias[stack].astype("<i4").tobytes(), packed.astype("i1").tobytes(),
                           self.tails[stack].tobytes()))
        if profile["threats"]:
            output.append(self.threats)
        return b"".join(output)


def select(net, width, threats, activations=None, buckets=None):
    """Rank the importance of each pair to the original affine outputs.

    Weight each output equally after normalizing its column norm. On sampled
    boards use RMS activity of each channel after centering, separately for
    the side to move, opponent, and output material stack.
    """
    importance = np.zeros(384)
    for stack, w in enumerate(net.heads.astype(float)):
        norm = np.linalg.norm(w, axis=1, keepdims=True)
        energy = np.sum((w / np.maximum(norm, 1)) ** 2, axis=0)
        if activations is not None:
            mask = buckets == stack
            if not mask.any():
                continue
            energy *= np.var(activations[mask].astype(float), axis=0) * mask.sum()
        importance += energy[:384] + energy[384:]
    mandatory = 128 if threats else 0
    take = width // 2 - mandatory
    if width % 128 or take < 0 or width > net.width:
        raise ValueError("Unsupported width or threat lane count")
    order = np.argsort(-importance[mandatory:], kind="stable")[:take] + mandatory
    return {"version": 1, "source_sha256": BASE_SHA, "threats": threats,
            "importance": "centered activation variance × normalized FC1 weight energy" if activations is not None
                          else "normalized FC1 weight energy",
            "pairs": np.r_[np.arange(mandatory), np.sort(order)].tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("profile", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--select-width", type=int)
    p.add_argument("--threats", action="store_true")
    p.add_argument("--activity", type=Path, help="NPZ containing x[n,768] and bucket[n]")
    args = p.parse_args()
    net = Hnn(args.base)
    if args.select_width:
        data = np.load(args.activity) if args.activity else None
        profile = select(net, args.select_width, args.threats, data["x"] if data else None,
                         data["bucket"] if data else None)
        args.profile.write_text(json.dumps(profile, indent=2) + "\n")
    else:
        profile = json.loads(args.profile.read_text())
    raw = net.materialize(profile)
    args.out.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest(), args.out)


if __name__ == "__main__":
    main()
