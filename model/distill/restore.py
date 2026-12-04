#!/usr/bin/env python3
"""Materialize a stored Jieqi NNUE student from the official November weights."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

OFFICIAL_SHA256 = '26f4fc895f20f2fd76a0965118782298246fbe0ba70b996badb1b58cffeb6040'
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'challengers' / 'compression'))


def patch_output(raw, profile):
    """Write the integer output bias and 32 coefficients in each native HNN stack."""
    width = struct.unpack_from('<I', raw, 12)[0]
    offset = 40 + 8671 * width * 2 + 8670 * 16 * 4
    stride = 64 + width * 16 + 1188
    modified = bytearray(raw)
    if len(profile['output']) != 16:
        raise ValueError('expected 16 output stacks')
    for b, output in enumerate(profile['output']):
        final = offset + (b + 1) * stride - 36
        struct.pack_into('<i32b', modified, final, output['bias'], *output['weight'])
    return bytes(modified)


def materialize(base, filename):
    profile = json.loads(filename.read_text())
    rebuild_features = any(key in profile for key in ('heads', 'bias', 'tails_hex', 'ft_correction'))
    if 'output' in profile and not rebuild_features and profile['threats'] and profile['pairs'] == list(range(384)):
        raw = base.read_bytes()
        if hashlib.sha256(raw).hexdigest() != OFFICIAL_SHA256:
            raise ValueError('incorrect official network checksum')
        return patch_output(raw, profile)

    from student import Hnn
    net = Hnn(base)
    if 'tails_hex' in profile:
        import numpy as np
        tails = [np.frombuffer(bytes.fromhex(s), dtype='u1') for s in profile['tails_hex']]
        if len(tails) != 16 or any(len(t) != 1188 for t in tails):
            raise ValueError('incorrect native head dimensions')
        net.tails = tails
    raw = net.materialize(profile)
    if 'ft_correction' in profile:
        from project_threats import patch_ft
        info = profile['ft_correction']
        delta = filename.with_name(info['filename'])
        if hashlib.sha256(delta.read_bytes()).hexdigest() != info['sha256']:
            raise ValueError('incorrect transformer delta')
        raw = patch_ft(raw, profile['pairs'], delta)
    if 'output' in profile:
        raw = patch_output(raw, profile)
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'profile', 'out'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    raw = materialize(args.base, args.profile)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest(), args.out)


if __name__ == '__main__':
    main()
