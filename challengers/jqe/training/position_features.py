"""Archive all JQE native sparse piece-square and urn features in deal order."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('extractor', type=Path)
    p.add_argument('net', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    fens = gzip.open(HERE / 'data/fens.txt.gz', 'rb').read()
    raw = subprocess.check_output([args.extractor, args.net, '--features'], input=fens)
    features = np.frombuffer(raw, dtype='<i2').reshape(-1, 2, 62)
    if len(features) != len(fens.splitlines()):
        raise ValueError('Native features and FEN rows differ')
    args.out.mkdir(exist_ok=True, parents=True)
    blocks = []
    for index, start in enumerate(range(0, len(features), 20000)):
        block = features[start:start + 20000]
        path = args.out / f'features-{index:02d}.zst'
        packed = subprocess.check_output(['zstd', '--single-thread', '-8', '-qc'],
                                         input=block.transpose(1, 2, 0).tobytes())
        if len(packed) > 7 * 2**20:
            raise ValueError('Feature block exceeds Git transfer size')
        path.write_bytes(packed)
        blocks.append(dict(file=path.name, rows=len(block), raw_sha256=digest(block.tobytes()),
                           bytes=len(packed), sha256=digest(packed)))
    record = dict(shape=list(features.shape), dtype='<i2', layout='[position,perspective,active feature id or -1]',
                  sha256=digest(raw), blocks=blocks)
    (args.out / 'manifest.json').write_text(json.dumps(record, indent=2) + '\n')
    print(len(raw), record['sha256'], sum(item['bytes'] for item in blocks))


if __name__ == '__main__':
    main()
