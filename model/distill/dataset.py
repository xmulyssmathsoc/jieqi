#!/usr/bin/env python3
"""Replay public positions, dump native integer activations, label FC1 with the November net."""
import argparse
import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from train import RUN, SQUARE, START
sys.path.insert(0, str(HERE.parents[1] / 'challengers' / 'compression'))
from student import Hnn

DT_META = np.dtype([('meta','<i4',(6,)), ('x','u1',(768,))])


def positions(source):
    for file in sorted(source.glob('*/games.jsonl.gz')):
        for line in gzip.open(file, 'rt'):
            g = json.loads(line)
            board = list(START)
            pools = [dict.fromkeys('RNBACPrnbacp', 2) for _ in range(2)]
            for pool in pools:
                pool['P'] = pool['p'] = 5
            clock = 0
            for ply, event in enumerate(g['moves']):
                side = ply % 2
                src, dst = SQUARE[event['m'][:2]], SQUARE[event['m'][2:]]
                pc, victim = board[src], board[dst]
                if ply >= 4 and (ply+g['pair']) % 3 == 0:
                    ranks = [''.join(board[i:i+9]) for i in range(81,-1,-9)]
                    compressed = RUN.sub(lambda m: str(len(m.group())), '/'.join(ranks))
                    inventory = ''.join(f'{ch}{n}' for ch,n in pools[side].items() if n)
                    fen = f"{compressed} {'b' if side else 'w'} {inventory or '-'} {clock} {1+ply//2}"
                    yield fen, int(int(g['seed']) % 5 != 0), int(bool(victim != '.' or event['r']))
                if event['r']:
                    pc = event['r'].lower() if side else event['r'].upper()
                    for pool in pools:
                        pool[pc] -= 1
                if victim.upper() == 'X':
                    observed = event['c'].upper() if side else event['c'].lower()
                    pools[side][observed] -= 1
                clock = 0 if victim != '.' else clock+1
                board[src], board[dst] = '.', pc


def extract(extractor, network, fens):
    run = subprocess.run([extractor, network], input=('\n'.join(fens)+'\n').encode(),
                         stdout=subprocess.PIPE, check=True)
    return np.frombuffer(run.stdout, dtype=DT_META)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--games', type=Path, required=True)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--extractor', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    fens, train, tactical = zip(*positions(args.games))
    with gzip.open(args.out/'fens.txt.gz', 'wt') as f:
        f.write('\n'.join(fens)+'\n')
    rec = extract(args.extractor, args.base, fens)
    n = len(fens)
    assert len(rec) == n
    net = Hnn(args.base)
    bucket = rec['meta'][:, 0].astype('u1')
    y = np.empty((n,16),dtype='i4')
    for b in range(16):
        mask = bucket == b
        # All affine accumulations are small enough to be exact in float64.
        y[mask] = (rec['x'][mask].astype('f8') @ net.heads[b].astype('f8').T + net.bias[b]).astype('i4')
    np.savez(args.out/'full.npz', x=rec['x'], bucket=bucket, y=y, meta=rec['meta'],
             train=np.array(train, bool), tactical=np.array(tactical,bool))
    print(n, 'positions', int(np.sum(train)), 'train', n - int(np.sum(train)), 'held-out')


if __name__ == '__main__':
    main()
