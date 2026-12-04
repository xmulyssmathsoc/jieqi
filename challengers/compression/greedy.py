"""Select NNUE product-channel groups by the affine teacher variation they explain.

A pair contributes two columns, one for each board perspective. Group forward
selection conditions on already retained channels. Only training positions
and their teacher activations are accepted by this function.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from student import BASE_SHA


def select_pairs(features, bucket, targets, width, threats, independent=False):
    half = features.shape[1] // 2
    if width % 128 or width > features.shape[1] or (threats and width < 256):
        raise ValueError("Incompatible dimensions")
    cov = np.zeros((2 * half, 2 * half), dtype=float)
    response = np.zeros((2 * half, 16 * targets.shape[1]), dtype=float)
    for b in range(16):
        x = features[bucket == b].astype(float)
        if len(x) < 2:
            continue
        y = targets[bucket == b].astype(float)
        x -= x.mean(axis=0)
        y -= y.mean(axis=0)
        y /= np.maximum(y.std(axis=0), 1)
        cov += x.T @ x
        begin = b * targets.shape[1]
        response[:, begin:begin + targets.shape[1]] = (x.T @ y) / np.sqrt(len(y))
    cov.flat[::len(cov)+1] += np.maximum(cov.diagonal().mean() * 0.002, 1)
    chosen = []
    eligible = np.ones(half, dtype=bool)
    if independent:
        if threats or width // 2 > half - 128:
            raise ValueError("Independent channels must be outside the 128-lane threat subspace")
        eligible[:128] = False
    for step in range(width // 2):
        if threats and step < 128:
            best = step
        else:
            variances = cov.diagonal()
            a, c = variances[:half], variances[half:]
            b = cov.diagonal(offset=half)
            u, v = response[:half], response[half:]
            gain = (c * np.einsum("ij,ij->i", u, u) + a * np.einsum("ij,ij->i", v, v)
                    - 2 * b * np.einsum("ij,ij->i", u, v)) / np.maximum(a * c - b * b, 1e-9)
            gain[~eligible] = -np.inf
            best = int(np.argmax(gain))
        eligible[best] = False
        chosen.append(best)
        for j in (best, best + half):
            col = cov[:, j].copy()
            direction = col / cov[j, j]
            response -= np.outer(direction, response[j].copy())
            cov -= np.outer(direction, col)
    return {"version": 1, "source_sha256": BASE_SHA, "threats": threats,
            "non_threat_lanes_only": independent,
            "importance": "conditional two-perspective group regression onto bucket teacher activations",
            "pairs": sorted(chosen)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--width", type=int, default=384)
    variant = parser.add_mutually_exclusive_group(required=True)
    variant.add_argument("--threats", action="store_true")
    variant.add_argument("--independent", action="store_true",
                         help="Select only paired lanes whose values are unchanged when threats are removed")
    args = parser.parse_args()
    with np.load(args.data) as data:
        train = data["train"].astype(bool)
        profile = select_pairs(data["x"][train], data["bucket"][train], data["y"][train],
                               args.width, args.threats, args.independent)
    args.profile.write_text(json.dumps(profile, indent=2) + "\n")
