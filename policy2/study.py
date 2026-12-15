"""Register and run the two comparator arms at a higher fixed node budget."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import secrets
import subprocess
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'research'))
from check_holdout import planned_deals

STUDY=HERE/'depth-study'
PROTOCOL=STUDY/'protocol.json'
V1='.cache/quiet-policy/engine'
V2='.cache/policy2/engine'
BASE='.cache/AB-JChess-20261127/abjchess-android-x86_64'
NET='.cache/AB-JChess-20261127/abjchess-20261127.nnue'


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def write(path,obj):path.write_text(json.dumps(obj,indent=2)+'\n')


def inventory():
    deals=set(str(g['seed']) for g in json.loads((HERE/'dataset.json').read_text())['deals'])
    for f in (ROOT/'research/data/jqe-formal').glob('*/games.jsonl.gz'):
        for line in gzip.open(f,'rt'):deals.add(str(json.loads(line)['seed']))
    for f in ROOT.rglob('manifest.json'):
        if '.cache' in f.parts or STUDY in f.parents:continue
        manifest=json.loads(f.read_text())
        if isinstance(manifest,dict) and {'seed','pairs','candidate','baseline'}<=manifest.keys():
            deals.update(planned_deals(manifest['seed'],manifest['pairs']))
    for f in (ROOT/'selfplay').glob('round*/shards/shard-*/games.json'):
        deals.update(str(g['deal']) for g in json.loads(f.read_text())['games'])
    return deals


def freeze():
    if PROTOCOL.exists():raise ValueError('A depth study has already been registered')
    STUDY.mkdir(exist_ok=True)
    seed=secrets.randbits(32)
    planned=planned_deals(seed,32)
    prior=inventory()
    overlap=sorted(planned & prior)
    if overlap:raise ValueError(f'Generated deals had overlap: {overlap}')
    components=[V1,V2,BASE,NET,'arena/build/libjieqi_rules.so','arena/match.py','arena/audit.py','arena/timing.py',
                'model/policy/order.json','policy2/weights.json','policy2/context.h','policy2/study.py']
    protocol=dict(stage='development, frozen two-arm node-budget study',seed=seed,pairs=32,nodes=65536,threads=1,hash_mib=16,jobs=1,ponder=False,
                   ordering='One uninterrupted single-worker arm after another; order determined by seed parity before play.',
                   arms=['v1','v2'] if seed%2==0 else ['v2','v1'],engines={'v1':V1,'v2':V2,'baseline':BASE},net=NET,
                   blinded_deal_ids=sorted(planned),previous_corpus_deal_ids=len(prior),overlap=overlap,
                   source_8192_development_seed=3604297038,
                   endpoint='Raw board wins / 64 for each arm against official AB. Draws counted separately. Both arms completed and replayed.',
                   paired_contrast='Within each deal compare candidate wins across the same two colours, report V2 minus V1 and a paired 95% bootstrap interval across 32 deals.',
                   technical='Any protocol failure remains visible and must be resolved before interpreting outcomes.',
                   decision='Among arms winning >55% in this development study, choose the higher raw win count for a separate independent formal test. If tied prefer V1. If neither passes, send both results without promotion.',
                   performance='Record p50 and mean response time, and last UCI info-reported nodes and depth. Omissions remain visible; final completed-iteration counters may differ from total work.',
                   sha256={name:digest(ROOT/name) for name in components})
    write(PROTOCOL,protocol)
    print(seed,protocol['arms'],len(prior),flush=True)


def arm(game,arm,name):
    p=STUDY/name;p.mkdir(exist_ok=True)
    cmd=[sys.executable,ROOT/'arena/match.py','--candidate',ROOT/game['engines'][arm],'--candidate-option',f"EvalFile={ROOT/game['net']}",
         '--baseline',ROOT/game['engines']['baseline'],'--baseline-option',f"EvalFile={ROOT/game['net']}",'--nodes',str(game['nodes']),
         '--hash',str(game['hash_mib']),'--pairs',str(game['pairs']),'--jobs','1','--seed',str(game['seed']),'--out',p]
    with (p/'run.log').open('a') as out:subprocess.run(cmd,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,check=True)
    for module,file in [('arena/audit.py','replay.log'),('research/summarize.py','paired.json'),('arena/timing.py','timing.json')]:
        with (p/file).open('w') as out:subprocess.run([sys.executable,ROOT/module,p],cwd=ROOT,stdout=out,check=True)


def contrast(v1,v2,out):
    rows=[];result={}
    for name,p in [('v1',v1),('v2',v2)]:
        d=json.loads((p/'paired.json').read_text());assert d['complete'] and d['technical']==0
        result[name]={k:d[k] for k in ['wins','draws','losses','win_rate','score_rate','paired_bootstrap_95']}
        result[name]['timing']=json.loads((p/'timing.json').read_text())
        games=[json.loads(l) for l in (p/'games.jsonl').read_text().splitlines()]
        rows.append({(g['seed'],g['red']):int(g['winner']=='candidate') for g in games})
    if rows[0].keys()!=rows[1].keys() or len(rows[0])!=64:raise ValueError('Compared deals differ')
    bydeal={}
    for key,v in rows[1].items():bydeal[key[0]]=bydeal.get(key[0],0)+(v-rows[0][key])
    delta=np.asarray(list(bydeal.values()),dtype='f8')/2
    rng=np.random.default_rng(20261204)
    samples=np.mean(rng.choice(delta,size=(50000,len(delta)),replace=True),axis=1)
    result.update(v2_minus_v1_wins=int(2*delta.sum()),v2_minus_v1_win_rate=float(delta.mean()),
                  paired_95=np.quantile(samples,[.025,.975],method='inverted_cdf').tolist(),per_deal_win_difference=bydeal,
                  per_game_change_histogram=dict(Counter(str(rows[1][k]-v) for k,v in rows[0].items())))
    write(out,result)
    return result


def run():
    g=json.loads(PROTOCOL.read_text())
    if any(digest(ROOT/f)!=expected for f,expected in g['sha256'].items()):raise ValueError('Frozen component changed')
    for name in g['arms']:arm(g,name,name)
    result=contrast(STUDY/'v1',STUDY/'v2',STUDY/'contrast.json')
    print({k:(result[k]['wins'],result[k]['draws'],result[k]['losses']) for k in ('v1','v2')},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['freeze','run','short-contrast']);a=p.parse_args()
    if a.action=='freeze':freeze()
    elif a.action=='run':run()
    else:contrast(HERE/'v1-control-8192',HERE/'dev-8192',HERE/'contrast-8192.json')
