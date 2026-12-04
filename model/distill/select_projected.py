#!/usr/bin/env python3
"""Rank the surrogate transformer's channel pairs by their teacher FC1 contribution."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'challengers'/'compression'))
from greedy import select_pairs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--width',type=int,default=384)
    a=p.parse_args()
    full=np.load(a.data/'full.npz')
    train=full['train'].astype(bool)
    x=np.load(a.data/'corrected.npy',mmap_mode='r')
    profile=select_pairs(x[train],full['bucket'][train],full['y'][train],a.width,False)
    a.out.write_text(json.dumps(profile,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
