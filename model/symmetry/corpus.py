#!/usr/bin/env python3
"""Score both orientations of every archived observer FEN without running a search."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from study import engine_scores, reflect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('engine', 'network', 'fens', 'activations', 'checks', 'out'):
        parser.add_argument('--' + field, type=Path, required=True)
    args = parser.parse_args()
    with gzip.open(args.fens, 'rb') as source:
        fen_bytes = source.read()
    fens = fen_bytes.decode().splitlines()
    expected = np.load(args.activations)['meta'][:, 1]
    if len(expected) != len(fens):
        raise ValueError('Original corpus was not aligned')
    result = np.empty((len(fens), 2),dtype='<i4')
    for start in range(0, len(fens), 10000):
        group = fens[start:start+10000]
        selection = slice(start, start+len(group))
        result[selection, 0] = engine_scores(args.engine,args.network,group)
        result[selection, 1] = engine_scores(args.engine,args.network,[reflect(fen) for fen in group])
    if not np.array_equal(expected, result[:,0]):
        raise ValueError('Official original scores disagree with archived activation metadata')
    with gzip.open(args.checks,'rt') as records:
        for line in records:
            row = json.loads(line)
            if result[row['i']].tolist() != [row['official'],row['mirrored']]:
                raise ValueError('Mismatched paired teacher score')
    output = args.out/'all-scores.npz'
    np.savez_compressed(output,cp=result)
    delta = np.abs(np.diff(result,axis=1)[:,0])
    report = {'positions':len(fens), 'nonzero_disagreements':int((delta>0).sum()),
              'median_abs_difference_cp':float(np.median(delta)),
              'p95_abs_difference_cp':float(np.quantile(delta,.95)),
              'fen_text_sha256':hashlib.sha256(fen_bytes).hexdigest(),
              'scores_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),
              'array':{'key':'cp','dtype':str(result.dtype),'shape':list(result.shape),
                       'columns':['original','file_mirror']}}
    (args.out/'all-scores.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__ == '__main__':
    main()
