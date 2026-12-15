"""Fit a table-driven quiet policy to published games and official high-budget decisions."""
from collections import Counter
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
ROOT = PARENT.parent
sys.path.insert(0, str(PARENT))
import dataset
from jieqi.native import NativeRules
from jieqi.setup import square

module = importlib.util.spec_from_file_location('context_fit', PARENT / 'train.py')
context_fit = importlib.util.module_from_spec(module)
module.loader.exec_module(context_fit)
DIM = 5448
DEEP_MASS = .30


def read_deep(work):
    """Read only public actions. Deal identity controls splitting and deduplication."""
    sources = [PARENT / 'depth-study' / name / 'games.jsonl' for name in ('v1', 'v2')]
    games = [json.loads(line) for path in sources for line in path.read_text().splitlines()]
    deals = sorted({g['seed'] for g in games})
    # Stratify by whole deal, including both colour assignments and both opponents.
    by_hash = sorted(deals, key=lambda s: dataset.sha(f'phase-v3-split/{s}'.encode()))
    held = set(by_hash[:8])
    rules = NativeRules(ROOT / 'arena/build/libjieqi_rules.so')
    seen = set()
    raw = work / 'deep.bin'
    with raw.open('wb') as out, subprocess.Popen([ROOT / '.cache/policy2/tracer'],
            stdin=subprocess.PIPE, stdout=out, text=True) as tracer:
        for g in games:
            public_game = dict(seed=g['seed'], red=g['red'], black=g['black'],
                               moves=[dict(m=e['public'][:4], r=e['public'][4:]) for e in g['moves']])
            for side, board, pool, clock, ply, signature, label in dataset.positions(
                    public_game, 'baseline', 256, Counter()):
                if (signature, label) in seen:
                    continue
                quiet = [m for m in rules.legal_moves(board, side) if board[square(m[2:])] == '.']
                if len(quiet) < 2:
                    continue
                seen.add((signature, label))
                group = 1550 + deals.index(g['seed'])
                fold = 2 if g['seed'] in held else 0
                tracer.stdin.write(f'{group} {fold} 1 0 {label}\n')
                tracer.stdin.write(dataset.fen(board, side, pool, clock, ply) + '\n')
                tracer.stdin.write(' '.join(quiet) + '\n')
        tracer.stdin.close()
        if tracer.wait():
            raise RuntimeError('Native and referee legal lists disagree')
    return raw.read_bytes(), dict(deals=deals, held_deals=sorted(held), games=len(games),
        sha256={str(p.relative_to(ROOT)):dataset.sha(p.read_bytes()) for p in sources})


def main():
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        deep, provenance = read_deep(work)
        encoded = subprocess.check_output(['zstd', '-7', '--single-thread', '-qc'], input=deep)
        if subprocess.check_output(['zstd','-dqc'],input=encoded) != deep:
            raise ValueError('Deep choices failed lossless round-trip')
        (HERE/'deep-choices.bin.zst').write_bytes(encoded)
        general = dataset.restore(PARENT / 'choices')
        lib = work / 'objective.so'
        context_fit.compile_kernel(lib)
        corpus = context_fit.Corpus(general + deep, lib)
        group = corpus.groups[:, 0]
        public = group < 1550
        train = corpus.fold < 2
        high = ~public & train
        quality = (1-DEEP_MASS) * corpus.quality(public & train)
        quality[high] = DEEP_MASS / high.sum()
        parent = json.loads(context_fit.BASE.read_text())
        base = np.zeros(context_fit.DIM)
        base[:2248] = np.asarray(parent['weights']) / 256
        theta = base.copy()
        penalty = .00048
        gradient = np.empty_like(base)

        def loss(delta):
            theta[:DIM] = base[:DIM] + delta
            ce = corpus.so.objective(corpus.handle, theta.ctypes.data, quality.ctypes.data,
                                     gradient.ctypes.data, None)
            return ce + penalty * (delta @ delta), gradient[:DIM] + 2 * penalty * delta

        fitted = minimize(loss, np.zeros(DIM), method='L-BFGS-B', jac=True,
                          options=dict(maxiter=48, gtol=2.e-6, ftol=3.e-8, maxcor=8))
        theta[:DIM] = np.rint((base[:DIM] + fitted.x)*256) / 256
        metrics = {}
        for name, mask in [('external', public & ~train), ('official_65536', ~public & ~train)]:
            weights = mask.astype('f8') / mask.sum()
            metrics[name] = dict(deals=len(set(group[mask].tolist())), groups=int(mask.sum()))
            for model_name, model in [('v1', base), ('phase', theta)]:
                values = np.zeros((len(mask), 2))
                ce = corpus.so.objective(corpus.handle, model.ctypes.data, weights.ctypes.data,
                                         None, values.ctypes.data)
                metrics[name][model_name] = dict(nll=ce, top1=float(np.mean(values[mask,1] == 1)))
        result = dict(dimensions=DIM, scale=256, weights=np.rint(theta[:DIM]*256).astype(int).tolist())
        (HERE/'weights.json').write_text(json.dumps(result, separators=(',',':'))+'\n')
        report = dict(model_sha256=dataset.sha((HERE/'weights.json').read_bytes()),
                      external_sha256=dataset.sha(general), deep_sha256=dataset.sha(deep),
                      deep=provenance, external_fit_groups=int((public & train).sum()),
                      official_fit_groups=int(high.sum()), held=metrics, iterations=int(fitted.nit),
                      objective=float(fitted.fun), optimizer_message=str(fitted.message),
                      probability_mass_official=DEEP_MASS, penalty=penalty)
        (HERE/'fit.json').write_text(json.dumps(report,indent=2)+'\n')
        corpus.close()
        print(json.dumps({k:v for k,v in report.items() if k!='deep'}, indent=2))


if __name__ == '__main__':
    main()
