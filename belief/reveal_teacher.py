"""Query all legal reveal identities of development decisions with the pinned teacher."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'arena'))
from match import Engine, engine_spec, FAILURES

LETTERS = 'RNBACP'
BASE = ROOT / '.cache/AB-JChess-20261127/abjchess-android-x86_64'
NET = ROOT / '.cache/AB-JChess-20261127/abjchess-20261127.nnue'


def decisions(limit):
    proposals = {}
    for path in sorted((ROOT / 'tuning').glob('*/games.jsonl')):
        for line in path.open():
            game = json.loads(line)
            views = [[], []]
            # The moving player's own missing men always remain in its urn.
            public_pools = [Counter(R=2,N=2,B=2,A=2,C=2,P=5) for _ in range(2)]
            for ply, m in enumerate(game['moves']):
                side = ply % 2
                public, private = m['public'], m['capturer_only']
                if len(public) == 5:
                    pool = tuple(public_pools[side][c] for c in LETTERS)
                    if sum(n > 0 for n in pool) >= 2:
                        history = ' '.join(views[side])
                        key = (history + '/' + public[:4]).encode()
                        label = sha256(b'reveal-covariance-teacher-1/' + key).hexdigest()
                        if label not in proposals:
                            proposals[label] = dict(key=label, seed=game['seed'], ply=ply, history=history,
                                                    action=public[:4], counts=pool)
                    public_pools[side][public[-1].upper()] -= 1
                views[side].append(public + private)
                views[1-side].append(public)
    return [proposals[k] for k in sorted(proposals)[:limit]]


def query(engine, position, depth):
    engine.send('ucinewgame')
    engine.send('isready')
    engine.wait('readyok', 45)
    engine.send('position startpos moves ' + position)
    engine.send('go depth ' + str(depth))
    elapsed = time.monotonic() + 120
    scores = {}
    while True:
        line = engine.lines.get(timeout=max(.01, elapsed - time.monotonic()))
        if line is None or line.lower().startswith(tuple('info string ' + x for x in FAILURES)):
            raise RuntimeError((position, line))
        if line.startswith('bestmove'):
            if not scores:
                if line == 'bestmove 0000':
                    return [10000] * depth
                raise RuntimeError((position, line))
            latest = scores[min(scores)]
            result = []
            for d in range(1, depth + 1):
                latest = scores.get(d, latest)
                result.append(latest)
            return result
        reading = re.search(r'^info depth (\d+).*?score (mate|cp) (-?\d+)', line)
        if reading:
            d, kind, cp = int(reading[1]), reading[2], int(reading[3])
            scores[d] = -cp if kind == 'cp' else (10000 if cp <= 0 else -10000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=480)
    parser.add_argument('--depth', type=int, default=8)
    parser.add_argument('--out', type=Path, default=ROOT/'belief/reveal-teacher.jsonl')
    args = parser.parse_args()
    rows = decisions(args.count)
    spec = engine_spec(BASE, ['EvalFile=' + str(NET)])
    engine = Engine(spec, 16)
    completed = {json.loads(line)['key'] for line in args.out.open()} if args.out.is_file() else set()
    try:
        with args.out.open('a', buffering=1) as f:
            for row in rows:
                if row['key'] in completed:
                    continue
                row['scores'] = {}
                for c, n in zip(LETTERS, row['counts']):
                    if not n:
                        continue
                    move = row['action'] + (c.lower() if row['ply'] % 2 else c)
                    history = (row['history'] + ' ' + move).strip()
                    row['scores'][c] = query(engine, history, args.depth)
                f.write(json.dumps(row,separators=(',',':')) + '\n')
                completed.add(row['key'])
                if len(completed) % 40 == 0:
                    print(len(completed), 'full decisions', file=sys.stderr, flush=True)
    finally:
        engine.close()


if __name__ == '__main__':
    main()
