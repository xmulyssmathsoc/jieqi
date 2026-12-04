"""Read paired public-view histories and record private-capture lookahead effort."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--candidate', type=Path, default=ROOT / '.cache/capture-voi/bin/abjchess-x86-64-avx512icl')
parser.add_argument('--out', type=Path, default=ROOT/'belief/private-trace.jsonl')
args = parser.parse_args()
EXE = args.candidate.resolve(strict=True)
rows = [json.loads(l) for l in (ROOT/'belief/stratified-ms50-s50501/games.jsonl').read_text().splitlines()]
examples = []
for g in rows[:8]:
    views = [[], []]
    for ply, event in enumerate(g['moves']):
        mover = ply % 2
        # Test opportunities actually taken by old players, using only the history
        # before the move. The captured identity on this ply is never transmitted.
        if event['capturer_only']:
            examples.append((' '.join(views[mover]), g['seed'], ply))
        views[mover].append(event['public'] + event['capturer_only'])
        views[1 - mover].append(event['public'])
examples = list(dict.fromkeys(examples))[:28]
with subprocess.Popen([EXE], cwd=EXE.parent, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, env={**os.environ, 'JIEQI_CAPTURE_TRACE': '1'}) as p:
    def send(text):
        p.stdin.write(text + '\n'); p.stdin.flush()
    def until(prefix):
        log = []
        for raw in p.stdout:
            line = raw.strip()
            log.append(line)
            if line.startswith(prefix):
                return log
        raise RuntimeError(log)
    send('uci'); until('uciok')
    send('setoption name Hash value 16'); send('isready'); until('readyok')
    with args.out.open('w') as f:
        for history, seed, ply in examples:
            send('ucinewgame')
            send('position startpos' + (' moves ' + history if history else ''))
            start = time.monotonic()
            send('go movetime 50')
            lines = until('bestmove')
            trace = next((l for l in lines if l.startswith('capture-information ')), None)
            if not trace:
                raise RuntimeError(lines)
            fields = re.fullmatch(r'capture-information moves (\d+) evals (\d+) max_cp (\d+) us (\d+)', trace)
            e = dict(seed=seed, ply=ply, history=history, bestmove=lines[-1], elapsed_ms=1000*(time.monotonic()-start))
            e.update(zip(('captures', 'statics', 'max_abs_delta_cp','budget_us'), map(int,fields.groups())))
            print(json.dumps(e, separators=(',',':')),file=f)
    send('quit')
