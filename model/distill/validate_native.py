#!/usr/bin/env python3
"""Decode a stored student with the native evaluator and check its held-out score error."""
import argparse
import gzip
import hashlib
import json
import struct
import subprocess
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('extractor', 'data', 'profile', 'net', 'out'):
        parser.add_argument('--' + field, type=Path, required=True)
    args = parser.parse_args()
    full = np.load(args.data / 'full.npz')
    valid = ~full['train']
    teacher = full['meta'][valid, 1]
    with gzip.open(args.data / 'fens.txt.gz', 'rt') as records:
        fens = [line for line, retain in zip(records, valid, strict=True) if retain]
    raw = args.net.read_bytes()
    width = struct.unpack_from('<I', raw, 12)[0]
    dtype = np.dtype([('meta', '<i4', (6,)), ('x', 'u1', (width,))])
    run = subprocess.run([args.extractor, args.net], input=''.join(fens).encode(),
                         stdout=subprocess.PIPE, check=True)
    positions = np.frombuffer(run.stdout, dtype=dtype)
    delta = positions['meta'][:, 1].astype(float) - teacher
    observed = {'mae': round(float(np.abs(delta).mean()), 3),
                'rmse': round(float(np.sqrt((delta**2).mean())), 3)}
    fitted = json.loads(args.profile.read_text())['distillation']['final_validation']
    if observed != fitted:
        raise ValueError(f'Native scores {observed} disagree with fitted network {fitted}')
    report = {'positions': len(teacher), 'network_sha256': hashlib.sha256(raw).hexdigest(),
              'bytes': len(raw), 'native_validation': observed}
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(report)


if __name__ == '__main__':
    main()
