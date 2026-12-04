#!/usr/bin/env python3
"""Build the residual NNUE from the exact original AB-JChess network."""
import argparse
import hashlib
import json
import os
import struct
import tempfile
from pathlib import Path

BASE_SHA256 = '26f4fc895f20f2fd76a0965118782298246fbe0ba70b996badb1b58cffeb6040'


def materialize(base, weights, dest):
    raw = bytearray(base.read_bytes())
    if hashlib.sha256(raw).hexdigest() != BASE_SHA256:
        raise ValueError('expected uncompressed abjchess-20261127.nnue')
    version, width, features, scheme, buckets = struct.unpack_from('<5I', raw, 8)
    if raw[:8] != b'JQHNNUE1' or (version, width, scheme, buckets) != (1, 768, 3, 16):
        raise ValueError('unsupported network header')
    delta = json.loads(weights.read_text())
    coeff = delta['weights_cp']
    if delta['format'] != 1 or delta['pieces'] != 'KRNBACPX' or [len(x) for x in coeff] != [400, 400]:
        raise ValueError('unsupported weight format')
    # The PSQT contribution is (own accumulator - opponent accumulator) / 2 / 16.
    # Use equal and opposite increments for the two perspectives.
    start = 40 + 2 * width * (1 + features)
    for kb in range(6):
        for colour in (0, 1):
            for kind in range(8):
                for sq in range(90):
                    rank, file = divmod(sq, 9)
                    own_rank = 9 - rank if colour else rank
                    feature = kind * 50 + own_rank * 5 + min(file, 8 - file)
                    row = kb * 1440 + (colour * 8 + kind) * 90 + sq
                    offset = start + row * buckets * 4
                    values = list(struct.unpack_from('<16i', raw, offset))
                    for b in range(16):
                        values[b] += coeff[int(b >= 8)][feature] * (-16 if colour else 16)
                    struct.pack_into('<16i', raw, offset, *values)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
        out.write(raw)
        tmp = out.name
    os.replace(tmp, dest)
    return hashlib.sha256(raw).hexdigest()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path, help='original raw abjchess-20261127.nnue')
    p.add_argument('out', type=Path)
    p.add_argument('--weights', type=Path, default=Path(__file__).with_name('residual.json'))
    args = p.parse_args()
    print(materialize(args.base, args.weights, args.out), args.out)
