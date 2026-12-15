"""Replay the played UCI histories and record the terminal node counter for each original search."""
from collections import defaultdict
from contextlib import ExitStack
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
from arena.match import Engine

COUNTER = re.compile(r'info string vtime \d+ nodes (\d+)$')
def describe(values):
    s = sorted(values)
    return dict(n=len(s),minimum=s[0],maximum=s[-1],mean=statistics.mean(s),
                median=statistics.median(s),p95=s[math.ceil(.95*len(s))-1],
                below_request=sum(v<8192 for v in s),above_request=sum(v>8192 for v in s))

def replay_game(g,cfg):
    history = {'red':[], 'black':[]}
    totals = []
    with ExitStack() as stack:
        engines={}
        for color in ('red','black'):
            e=Engine(cfg[g[color]],cfg['hash_mb'])
            stack.callback(e.close)
            e.send('setoption name NodesTime value 1000')
            e.send('ucinewgame')
            e.send('isready')
            e.wait('readyok',45)
            engines[color]=e
        for ply,move in enumerate(g['moves']):
            color='black' if ply%2 else 'red'
            other='red' if ply%2 else 'black'
            e=engines[color]
            line='position startpos'
            if history[color]: line+=' moves '+' '.join(history[color])
            e.send(line)
            e.send('go '+cfg['go'])
            counter=None
            while True:
                text=e.lines.get(timeout=90)
                if not text: raise RuntimeError('Premature UCI exit')
                if text.startswith('bestmove '): break
                if m:=COUNTER.fullmatch(text): counter=int(m[1])
            if counter is None: raise RuntimeError('Final node counter missing')
            reported=text.split()[1]
            totals.append([counter,reported])
            # Follow the actual recorded move, also when diagnosing a mismatch.
            history[color].append(move['public']+move['capturer_only'])
            history[other].append(move['public'])
    return dict(pair=g['pair'],seed=g['seed'],red=g['red'],plies=totals)

def main():
    cfg=json.loads((HERE/'manifest.json').read_text())
    freeze=json.loads((HERE/'freeze.json').read_text())
    for side in ('candidate','baseline'):
        for key,path in [('engine',cfg[side]['path']),('EvalFile',cfg[side]['options']['EvalFile'])]:
            if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=freeze[side][key]:
                raise ValueError(f'Frozen {side} {key} changed')
    path=HERE/'games.jsonl'
    games=list(map(json.loads,path.read_text().splitlines()))
    audit=json.loads((HERE/'paired.json').read_text())
    if not audit['complete'] or len(games)!=200 or audit['technical']: raise ValueError('Original match incomplete')
    work=ROOT/'.cache/rootpolicy/effort/formal-nodes.jsonl'
    work.parent.mkdir(parents=True,exist_ok=True)
    done={}
    if work.exists():
        for r in map(json.loads,work.read_text().splitlines()):
            done[r['pair'],r['red']]=r
    with work.open('a') as f:
        for i,g in enumerate(games):
            key=g['pair'],g['red']
            if key not in done:
                done[key]=replay_game(g,cfg)
                f.write(json.dumps(done[key],separators=(',',':'))+'\n')
                f.flush()
            if (i+1)%25==0: print(i+1,'/',len(games),flush=True)
    counts=defaultdict(list)
    mismatches=defaultdict(int)
    result=[]
    for g in games:
        r=done[g['pair'],g['red']]
        if len(r['plies'])!=len(g['moves']) or r['seed']!=g['seed']: raise ValueError('Replay alignment error')
        result.append(json.dumps(r,separators=(',',':')))
        for ply,((n,actual),m) in enumerate(zip(r['plies'],g['moves'])):
            who=g['black' if ply%2 else 'red']
            counts[who].append(n)
            mismatches[who]+=int(actual!=m['public'][:4])
    data=('\n'.join(result)+'\n').encode()
    raw=HERE/'actual-resources.jsonl.gz'
    raw.write_bytes(gzip.compress(data,mtime=0))
    report=dict(games=len(games),plies=sum(map(len,counts.values())),frozen_node_request=8192,
                method='Re-run the complete original observer histories with terminal-counter output enabled (NodesTime=1000). One thread, 16 MiB, same go nodes 8192, same hash lifetime per game. This diagnostic reads reconstructed terminal counters, not original match wall clocks.',
                bestmove_mismatches=dict(mismatches),candidate=describe(counts['candidate']),
                baseline=describe(counts['baseline']),raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
                original_games_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (HERE/'actual-resources.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
