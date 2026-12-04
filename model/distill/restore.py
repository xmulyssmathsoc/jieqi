#!/usr/bin/env python3
"""Materialize one stored student, including its optional projected transformer."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'challengers'/'compression'))
from student import Hnn


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('base','profile','out'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    profile=json.loads(a.profile.read_text())
    net = Hnn(a.base)
    if 'tails_hex' in profile:
        import numpy as np
        tails = [np.frombuffer(bytes.fromhex(s), dtype='u1') for s in profile['tails_hex']]
        if len(tails) != 16 or any(len(t) != 1188 for t in tails):
            raise ValueError('incorrect native head dimensions')
        net.tails = tails
    raw = net.materialize(profile)
    if 'ft_correction' in profile:
        from project_threats import patch_ft
        info=profile['ft_correction']
        delta=a.profile.with_name(info['filename'])
        if hashlib.sha256(delta.read_bytes()).hexdigest()!=info['sha256']:
            raise ValueError('incorrect transformer delta')
        raw=patch_ft(raw,profile['pairs'],delta)
    if 'output' in profile:
        from depth_gap import patch_output
        raw=patch_output(raw,profile)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    a.out.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest(),a.out)


if __name__=='__main__':
    main()
