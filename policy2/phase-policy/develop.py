"""Freeze or replay a single 32-pair development benchmark against the official engine."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
import study

OUT = HERE / 'dev-32768'
DESIGN = OUT / 'design.json'
SEED = int.from_bytes(hashlib.sha256(b'jieqi-phase-policy-dev-32768-v1').digest()[:4], 'big')
CANDIDATE = '.cache/phase-policy/engine'


def freeze():
    OUT.mkdir(exist_ok=True)
    if DESIGN.exists():
        raise ValueError('Development design already exists')
    prior = study.inventory()
    prior.update(json.loads(study.PROTOCOL.read_text())['blinded_deal_ids'])
    planned = study.planned_deals(SEED, 32)
    overlap = sorted(planned & prior)
    if overlap or len(planned) != 32:
        raise ValueError('Development deals overlap or repeat')
    design = dict(stage='fixed development against AB-JChess 20261127', seed=SEED, pairs=32,
                  nodes=32768, threads=1, jobs=1, hash_mib=16, ponder=False,
                  candidate=CANDIDATE, official=study.BASE, network=study.NET,
                  decision='Submit to an independent 100-pair validation only if >55% of all 64 games are board wins and all games replay.',
                  prior_deals=len(prior), overlap=overlap, planned_deals=sorted(planned))
    sources = [CANDIDATE, study.BASE, study.NET, 'arena/match.py', 'arena/audit.py',
               'arena/build/libjieqi_rules.so','arena/timing.py','research/summarize.py',
               'policy2/phase-policy/weights.json','policy2/phase-policy/phase_policy.h',
               'policy2/phase-policy/fit.py','policy2/phase-policy/develop.py',
               'policy2/phase-policy/package.py','policy2/phase-policy/release/corresponding-source.tar.gz']
    design['sha256'] = {name: study.digest(ROOT/name) for name in sources}
    with DESIGN.open('x') as f:
        json.dump(design, f, indent=2)
        f.write('\n')


def run(output):
    d = json.loads(DESIGN.read_text())
    if any(study.digest(ROOT/name) != h for name,h in d['sha256'].items()):
        raise ValueError('A frozen component changed')
    output.mkdir(parents=True,exist_ok=True)
    cfg = [sys.executable, ROOT/'arena/match.py', '--candidate', ROOT/d['candidate'],
           '--candidate-option',f"EvalFile={ROOT/d['network']}", '--baseline', ROOT/d['official'],
           '--baseline-option',f"EvalFile={ROOT/d['network']}", '--nodes',str(d['nodes']),
           '--hash',str(d['hash_mib']), '--jobs',str(d['jobs']), '--pairs',str(d['pairs']),
           '--seed',str(d['seed']), '--out',output]
    with (output/'run.log').open('a') as f:
        subprocess.run(cfg, check=True, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    for tool, filename in [('arena/audit.py','replay.log'),('research/summarize.py','paired.json'),
                           ('arena/timing.py','timing.json')]:
        with (output/filename).open('w') as f:
            subprocess.run([sys.executable, ROOT/tool, output], check=True, stdout=f)
    print((output/'paired.json').read_text())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['freeze','run'])
    p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args()
    if args.action=='freeze':
        freeze()
    else:
        run(args.out.resolve())
