"""Freeze and play the 32-deal development test of the learned Maskfish move policy."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'research'))
from check_holdout import planned_deals


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=HERE/'dev-8192')
    p.add_argument('--seed',type=int,default=int.from_bytes(hashlib.sha256(b'jieqi-maskfish-policy2-dev-32-v1').digest()[:4],'big'))
    a=p.parse_args();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    own=planned_deals(a.seed,32)
    with (HERE/'dataset.json').open() as f: sources=json.load(f)
    public={str(g['seed']) for g in sources['deals']}
    older=set()
    for f in (ROOT/'research/data/jqe-formal').glob('*/games.jsonl.gz'):
        for row in gzip.open(f,'rt'): older.add(str(json.loads(row)['seed']))
    previous=set()
    for f in ROOT.rglob('manifest.json'):
        if '.cache' in f.parts or f.parent==a.out: continue
        try: m=json.loads(f.read_text())
        except (UnicodeDecodeError,json.JSONDecodeError): continue
        if isinstance(m,dict) and 'candidate' in m and 'baseline' in m and 'pairs' in m and 'seed' in m:
            previous.update(planned_deals(m['seed'],m['pairs']))
    for folder in (ROOT/'selfplay').glob('round*/shards/shard-*'):
        for g in json.loads((folder/'games.json').read_text())['games']: previous.add(str(g['deal']))
    overlap={k:sorted(own&s) for k,s in [('new_public',public),('old_public',older),('previous_matches_and_training',previous)]}
    if any(overlap.values()): raise ValueError(f'Development deals already used: {overlap}')
    bin=ROOT/'.cache/policy2/engine';base=ROOT/'.cache/AB-JChess-20261127/abjchess-android-x86_64';net=base.parent/'abjchess-20261127.nnue'
    tracked=[bin,base,net,ROOT/'arena/build/libjieqi_rules.so',ROOT/'arena/match.py',HERE/'weights.json',HERE/'context.h']
    design=dict(stage='independent development',pairs=32,seed=a.seed,nodes=8192,jobs=1,threads=1,hash_mib=16,
                score='wins / all games',compared_deals=dict(new_public=len(public),old_public=len(older),prior_arena_and_training=len(previous)),
                overlaps=overlap,sha256={str(f.relative_to(ROOT)):sha(f) for f in tracked})
    (a.out/'design.json').write_text(json.dumps(design,indent=2)+'\n')
    cmd=[sys.executable,ROOT/'arena/match.py','--candidate',bin,'--candidate-option',f'EvalFile={net}',
         '--baseline',base,'--baseline-option',f'EvalFile={net}','--nodes','8192','--threads','1','--hash','16','--jobs','1',
         '--pairs','32','--seed',str(a.seed),'--out',a.out]
    with (a.out/'run.log').open('w') as log: subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    for tool,file in [('arena/audit.py','replay.log'),('research/summarize.py','paired.json'),('arena/timing.py','timing.json')]:
        with (a.out/file).open('w') as out:subprocess.run([sys.executable,ROOT/tool,a.out],cwd=ROOT,stdout=out,check=True)
    print((a.out/'paired.json').read_text())


if __name__=='__main__':main()
