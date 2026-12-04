#!/usr/bin/env python3
"""Compare original and reflected Jieqi evaluations on frozen, deal-grouped search labels."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'model'))
sys.path.insert(0, str(ROOT / 'model' / 'distill'))
from dataset import extract
from project_threats import FT_DTYPE
from train import engine_scores
from quiet import unpack
from jieqi.native import NativeRules


def reflect(fen):
    board, rest = fen.split(' ', 1)
    ranks = board.split('/')
    if len(ranks) != 10 or any(sum(int(c) if c.isdigit() else 1 for c in r) != 9 for r in ranks):
        raise ValueError(f'Invalid 9x10 placement {board}')
    # Empty runs are canonical one-digit counts. Reversing each rank mirrors
    # every square of the run and keeps all colors, ranks, urns and clocks.
    return '/'.join(rank[::-1] for rank in ranks) + ' ' + rest


def move_reflection(move):
    convert = lambda f: chr(ord('a') + ord('i') - ord(f))
    return convert(move[0]) + move[1] + convert(move[2]) + move[3:]


def deal_ids(corpus):
    deals = []
    for path in sorted(corpus.glob('*/games.jsonl.gz')):
        with gzip.open(path, 'rt') as records:
            for line in records:
                game = json.loads(line)
                for ply in range(4, len(game['moves'])):
                    if (ply + game['pair']) % 3 == 0:
                        deals.append(int(game['seed']))
    return np.asarray(deals, dtype='u8')


def native_rows(extractor, network, fens):
    result = subprocess.run([extractor, network, '--ft'], input=('\n'.join(fens)+'\n').encode(),
                            stdout=subprocess.PIPE, check=True)
    return np.frombuffer(result.stdout, dtype=FT_DTYPE).reshape(-1, 2)


def validate_geometry(fens, mirrors, teacher_labels, original, reflected, rules):
    off_center = 0
    symmetric_boards = 0
    for i, (fen, mirror) in enumerate(zip(fens, mirrors, strict=True)):
        if reflect(mirror) != fen or fen.split(' ', 1)[1] != mirror.split(' ', 1)[1]:
            raise ValueError(f'Mirror involution or observer state failed at {i}')
        board, side = unpack(fen)
        mb, ms = unpack(mirror)
        if side != ms:
            raise ValueError('Side changed')
        moves = {move_reflection(m) for m in rules.legal_moves(board, side)}
        if moves != set(rules.legal_moves(mb, ms)) or rules.in_check(board, side) != rules.in_check(mb, ms):
            raise ValueError(f'Legal move/check symmetry failed at {i}')
        if move_reflection(teacher_labels[i]['move']) not in moves:
            raise ValueError(f'Expected mirror of teacher move to be legal at {i}')
        symmetric_boards += int(fen == mirror)
        for p, king in enumerate(('K','k')):
            centered = board.index(king) % 9 == 4
            rows = original[i,p]['rows']
            rows = rows[rows >= 0].astype(int)
            expected = rows + (8 - 2*(rows%9) if centered else 0)
            actual = reflected[i,p]['rows']
            if not np.array_equal(np.sort(expected), np.sort(actual[actual >= 0])):
                raise ValueError(f'Native piece-feature permutation failed at {i},{p}')
            if not centered:
                off_center += 1
                if not np.array_equal(original[i,p]['h'], reflected[i,p]['h']):
                    raise ValueError(f'Canonicalized threat activations changed at {i},{p}')
    return {'positions': len(fens), 'mirrored_legal_move_sets':len(fens),
            'mirrored_native_piece_feature_sets':2*len(fens), 'off_centred_identical_threat_activations':off_center,
            'exactly_symmetric_public_boards':symmetric_boards}


def score_report(candidates, search, cp, ordinary, mask):
    metrics = {}
    for name, score in candidates.items():
        error = expit(score[mask]/430) - search[mask]
        mae = np.abs(score[mask & ordinary] - cp[mask & ordinary])
        metrics[name] = {'mse': float(np.mean(error**2)), 'mean_probability_error': float(error.mean()),
                         'ordinary_score_mae_cp': float(mae.mean()), 'ordinary_score_count':len(mae)}
    return metrics


def paired_interval(error, seeds, n=20000):
    unique, index = np.unique(seeds, return_inverse=True)
    sums = np.bincount(index, weights=error)
    counts = np.bincount(index)
    rng = np.random.default_rng(44192017)
    values = []
    for start in range(0, n, 250):
        selected = rng.integers(0, len(unique), size=(min(250,n-start),len(unique)))
        values.extend(sums[selected].sum(axis=1)/counts[selected].sum(axis=1))
    return {'deal_clusters': len(unique), 'resamples': n, 'mean': float(error.mean()),
            'interval_95': np.quantile(values, [0.025,0.975]).tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('engine','network','extractor','corpus','data','labels','out'):
        p.add_argument('--'+key,type=Path,required=True)
    args = p.parse_args()
    protocol = json.loads((Path(__file__).with_name('protocol.json')).read_text())
    for path, key in [(args.engine,'released_engine_sha256'),(args.network,'base_network_sha256'),
                      (args.labels,'deep_teacher_sha256')]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != protocol[key]:
            raise ValueError(f'Incorrect {key}')
    labels = [json.loads(line) for line in args.labels.open()]
    ix = np.array([r['i'] for r in labels])
    original = [r['fen'] for r in labels]
    mirrors = [reflect(f) for f in original]
    dataset = np.load(args.data/'full.npz')
    deals = deal_ids(args.corpus)[ix]
    train = dataset['train'][ix]
    if not np.array_equal(train, deals % 5 != 0):
        raise ValueError('Archived split and reconstructed deal IDs disagree')
    reference = np.array(engine_scores(args.engine,args.network,original),dtype=int)
    mirrored = np.array(engine_scores(args.engine,args.network,mirrors),dtype=int)
    if not np.array_equal(reference,dataset['meta'][ix,1]):
        raise ValueError('Release original-FEN evaluations disagree with archived values')
    readback = extract(args.extractor,args.network,mirrors)
    if not np.array_equal(mirrored,readback['meta'][:,1]):
        raise ValueError('Release and native extractor disagree on reflected FEN')
    if not np.array_equal(readback['meta'][:,[0,4,5]],dataset['meta'][ix][:,[0,4,5]]):
        raise ValueError('Material stack, material count or no-capture clock changed')
    rules = NativeRules(ROOT/'arena'/'build'/'libjieqi_rules.so')
    checks = validate_geometry(original, mirrors, labels,
                               native_rows(args.extractor,args.network,original),
                               native_rows(args.extractor,args.network,mirrors),rules)
    args.out.mkdir(exist_ok=True,parents=True)
    cases = args.out/'paired.jsonl.gz'
    with cases.open('wb') as output, gzip.GzipFile(fileobj=output, mode='wb',mtime=0) as compressed:
        for i, row in enumerate(labels):
            record = {'i':row['i'], 'deal':str(deals[i]), 'train':bool(train[i]), 'fen':row['fen'],
                      'mirrored_fen':mirrors[i], 'score_type':row['type'], 'deep':row['score'],
                      'official':int(reference[i]), 'mirrored':int(mirrored[i])}
            compressed.write((json.dumps(record,separators=(',',':'))+'\n').encode())
    cp = np.array([r['score'] for r in labels],dtype=float)
    ordinary = np.array([r['type']=='cp' for r in labels])
    target = np.where(ordinary,expit(cp/430), (cp>0).astype(float))
    scores = {'original':reference, 'mirror':mirrored, 'average':(reference+mirrored)/2}
    metrics = {name:score_report(scores,target,cp,ordinary,mask) for name,mask in [('train',train),('holdout',~train)]}
    improvement = ((expit(scores['average']/430)-target)**2 - (expit(reference/430)-target)**2)
    interval = paired_interval(improvement[~train],deals[~train])
    gate = metrics['train']['average']['mse'] < metrics['train']['original']['mse'] and interval['interval_95'][1] < 0
    disagreement = abs(reference-mirrored)
    report = {'positions':len(ix), 'training':int(train.sum()), 'holdout':int((~train).sum()),
              'native_checks':checks, 'metrics':metrics, 'average_minus_original_holdout':interval,
              'mirrored_disagreement':{'nonzero':int((disagreement>0).sum()),
                                       'median_cp':float(np.median(disagreement)), 'p95_cp':float(np.quantile(disagreement,.95)),
                                       'max_cp':int(disagreement.max())}, 'distillation_gate':bool(gate),
              'paired_file_sha256':hashlib.sha256(cases.read_bytes()).hexdigest()}
    (args.out/'study.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
