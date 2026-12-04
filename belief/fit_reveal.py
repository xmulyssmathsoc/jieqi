"""Learn the covariance of deeper search corrections over possible revealed pieces."""
from collections import defaultdict
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import random
import numpy as np

HERE = Path(__file__).resolve().parent
TYPES = 'RNBACP'
HORIZONS = [(1,6), (1,7), (2,8)]


def observations(records):
    for r in records:
        split = 'validation' if sha256(('reveal-cov-split1/' + r['seed']).encode()).digest()[0] < 64 else 'train'
        p = np.array(r['counts'],dtype=float)
        p /= np.sum(p)
        table = np.array([r['scores'].get(c,[float('nan')]*8) for c in TYPES])
        e = 1 / (1 + np.exp(-np.clip(table,-10000,10000)/430))
        for shallow, deep in HORIZONS:
            x = e[:,shallow-1]
            # A saturated outcome typically changes less in probability space.
            scale = np.maximum(.08,4*x*(1-x))
            delta = e[:,deep-1] - x
            yield dict(key=r['key'], seed=r['seed'], horizons=[shallow,deep], split=split,
                       p=p, d=delta, scale=scale, z=delta/scale)


def estimate(data):
    z = np.array([r['z'] for r in data])
    # Pairwise-complete estimate for an urn with missing identities; diagonal
    # shrinkage reduces finite-sample cross-correlation. Project back to PSD.
    center = np.nanmean(z,axis=0)
    cov = np.empty((6,6))
    for i in range(6):
        for j in range(6):
            a,b = (z[:,k] - center[k] for k in (i,j))
            cov[i,j] = np.nanmean(a*b) * (1 if i == j else .85)
    values, vectors = np.linalg.eigh(cov)
    cov = (vectors * np.maximum(values,1e-8)) @ vectors.T
    return center, cov


def prediction(r, center, cov):
    idx = np.flatnonzero(r['p']>0)
    p,s,d = (r[k][idx] for k in ('p','scale','d'))
    residual_cov = cov[np.ix_(idx,idx)] * np.outer(s,s)
    cross = p @ residual_cov
    var = np.diag(residual_cov)
    weights = np.clip(cross/var,.08,1.5)
    # Expected reduction in posterior mean squared error for observing j.
    j = np.argmax(2*weights*cross - weights**2*var)
    mu = center[idx]*s
    prediction = p @ mu + weights[j] * (d[j] - mu[j])
    stock = np.argmax(p)
    return p@d, p[stock]*d[stock], prediction, TYPES[idx[stock]], TYPES[idx[j]]


def main():
    records = [json.loads(s) for s in (HERE/'reveal-teacher.jsonl').open()]
    if len(records) != 1600:
        raise ValueError(f'incomplete preregistered sample ({len(records)}/1600)')
    data = list(observations(records))
    fit = [r for r in data if r['split']=='train']
    test = [r for r in data if r['split']=='validation']
    center, cov = estimate(fit)
    groups = defaultdict(list)
    mse = np.zeros(2)
    mae = np.zeros(2)
    stock_anchor = 0
    detail = []
    for r in test:
        target,a,b,baseline_anchor,learned_anchor = prediction(r,center,cov)
        error = np.array([a,b])-target
        mse += error**2
        mae += abs(error)
        groups[r['seed']].append(error[1]**2-error[0]**2)
        stock_anchor += baseline_anchor == learned_anchor
        detail.append(dict(key=r['key'],seed=r['seed'],horizons=r['horizons'],exact_correction=target,
                           stock_correction=a,learned_correction=b,stock_identity=baseline_anchor,
                           learned_identity=learned_anchor))
    ms = mse/len(test)
    ma = mae/len(test)
    clusters = [(sum(x),len(x)) for x in groups.values()]
    rng = random.Random(50506)
    boots = []
    for _ in range(4000):
        sample = rng.choices(clusters,k=len(clusters))
        boots.append(sum(k for k,n in sample)/sum(n for k,n in sample))
    boots.sort()
    out = dict(fitted_mean=center.tolist(),fitted_covariance=cov.tolist(),letters=TYPES,horizons=HORIZONS,
               training_decisions=len(fit)//len(HORIZONS), validation_decisions=len(test)//len(HORIZONS),
               validation_layouts=len(groups),validation_mse=dict(stock=ms[0],learned=ms[1]),
               validation_mae=dict(stock=ma[0],learned=ma[1]),changed_anchor=1-stock_anchor/len(test),
               paired_validation_mse_change_ci95=[boots[100],boots[3899]])
    (HERE/'reveal-weights.json').write_text(json.dumps(out,indent=2)+'\n')
    with (HERE/'reveal-validation.jsonl.gz').open('wb') as raw, gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as gz, io.TextIOWrapper(gz) as target:
        for row in detail:
            print(json.dumps(row,separators=(',',':')),file=target)
    print(json.dumps({k:v for k,v in out.items() if not k.startswith('fitted_')}))


if __name__ == '__main__':
    main()
