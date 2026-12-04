#!/usr/bin/env python3
"""Generate deterministic, side-to-move search labels with the genuine released AB program."""
import argparse
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'arena'))
from match import Engine, engine_spec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--engine', type=Path, required=True)
    p.add_argument('--net', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--nodes', type=int, default=16384)
    p.add_argument('--count', type=int, default=8000)
    args = p.parse_args()
    fens = gzip.open(args.data/'fens.txt.gz', 'rt').read().splitlines()
    rng = np.random.default_rng(1700313)
    selected = rng.choice(len(fens), args.count, replace=False)
    spec = engine_spec(str(args.engine), ['EvalFile=' + str(args.net)])
    engine = Engine(spec, 16)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(engine_sha256=spec['sha256']['engine'], net_sha256=spec['sha256']['EvalFile'],
                    nodes=args.nodes, seed=1700313, count=args.count,
                    fens_sha256=hashlib.sha256(('\n'.join(fens)+'\n').encode()).hexdigest())
    mp = args.out/'manifest.json'
    results = args.out/'teacher.jsonl'
    if mp.exists() and json.loads(mp.read_text()) != manifest:
        raise ValueError('dataset or teacher configuration changed')
    mp.write_text(json.dumps(manifest,indent=2)+'\n')
    done = set()
    if results.exists():
        done = {json.loads(line)['i'] for line in results.open()}
    try:
        with results.open('a') as f:
            for ix in selected:
                i = int(ix)
                if i in done:
                    continue
                engine.send('ucinewgame')
                engine.send('position fen ' + fens[i])
                engine.send('go nodes ' + str(args.nodes))
                move, info = engine.wait('bestmove',90)
                score = re.search(r'\bscore (cp|mate) (-?\d+)', info)
                if not score:
                    raise ValueError(f'no score for input {i}: {move} {info}')
                record = dict(i=i,
                              fen=fens[i], move=move.split()[1], type=score[1], score=int(score[2]))
                for field in ['nodes','depth']:
                    m = re.search(r'\b'+field+r' (\d+)', info)
                    record[field] = int(m[1]) if m else None
                f.write(json.dumps(record,separators=(',',':'))+'\n')
                if len(done) % 100 == 0:
                    f.flush()
                done.add(i)
    finally:
        engine.close()


if __name__ == '__main__':
    main()
