"""Build the position-dependent quiet-move corpus from public observations and legal alternatives."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'arena/referee'))
from jieqi.native import NativeRules
from jieqi.setup import Color, square
sys.path.insert(0, str(ROOT / 'model'))
from train import START, SQUARE, RUN

SOURCES = ('longclock/c300t8-v015g-abjchess', 'exploiter/xpl-xpl1-e2-r5', 'exploiter/xpl-xpl1-e1-r5',
           'exploiter/xpl-xpl1-sel-r5', 'exploiter/xpl-xpl1-sel-r4', 'exploiter/xpl-xpl1-sel-r6')
# Better teachers get first claim if the very same deal, public board and label occur repeatedly.
TIERS = ((0, 'v015g', 100), (0, 'abjchess', 80), (1, 'champ', 75), (1, 'x', 55),
         (2, 'champ', 42), (3, 'champ', 42), (4, 'champ', 42), (5, 'champ', 42),
         (2, 'x', 28), (3, 'x', 28), (4, 'x', 28), (5, 'x', 28))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fold(seed):
    value = hashlib.sha256(f'jieqi-policy2-deal-v1/{int(seed)}'.encode()).digest()[0]
    return 2 if value < 38 else int(value < 70)


def positions(game, player, threshold, counts):
    board = list(START)
    pool = {ch: (5 if ch.upper() == 'P' else 2) for ch in 'RNBACPrnbacp'}
    clock = 0
    for ply, event in enumerate(game['moves']):
        side = Color.BLACK if ply % 2 else Color.RED
        src, dst = SQUARE[event['m'][:2]], SQUARE[event['m'][2:]]
        moving = board[src]
        occupied = board[dst] != '.'
        if not occupied and game[side.value] == player:
            counts['recorded_quiet'] += 1
            public = ''.join(board)
            state = f"{game['seed']}/{ply%2}/{public}".encode()
            signature = hashlib.blake2b(state, digest_size=16).digest()
            if signature[0] < threshold:
                yield side, public, pool, clock, ply, signature, event['m']
        reveal = event['r']
        if reveal:
            if moving.upper() != 'X': raise ValueError('Public reveal by an open piece')
            moving = reveal.lower() if side == Color.BLACK else reveal.upper()
            pool[moving] -= 1
        board[src], board[dst] = '.', moving
        clock = 0 if occupied else clock + 1


def fen(public, side, pool, clock, ply):
    diagram = '/'.join(public[r:r+9] for r in range(81, -1, -9))
    diagram = RUN.sub(lambda m: str(len(m.group(0))), diagram)
    inventory = ''.join(f'{k}{v}' for k,v in pool.items() if v)
    return f"{diagram} {'b' if side == Color.BLACK else 'w'} {inventory or '-'} {clock} {ply//2+1}"


def pack(source, archive):
    archive.mkdir(parents=True, exist_ok=True)
    raw = source.read_bytes()
    blocks = []
    for i, off in enumerate(range(0, len(raw), 6 * 2**20)):
        chunk = raw[off:off+6*2**20]
        compressed = subprocess.check_output(['zstd', '-7', '--single-thread', '-qc'], input=chunk)
        path = archive / f'choices-{i:02d}.zst'
        path.write_bytes(compressed)
        blocks.append(dict(file=path.name, raw_sha256=sha(chunk), sha256=sha(compressed), bytes=len(compressed)))
    manifest = dict(raw_bytes=len(raw), sha256=sha(raw), blocks=blocks)
    (archive / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def restore(archive):
    manifest = json.loads((archive / 'manifest.json').read_text())
    blocks = []
    for b in manifest['blocks']:
        compressed = (archive / b['file']).read_bytes()
        if sha(compressed) != b['sha256']: raise ValueError('Damaged compressed choices')
        chunk = subprocess.check_output(['zstd', '-dqc'], input=compressed)
        if sha(chunk) != b['raw_sha256']: raise ValueError('Damaged choice rows')
        blocks.append(chunk)
    raw = b''.join(blocks)
    if len(raw) != manifest['raw_bytes'] or sha(raw) != manifest['sha256']: raise ValueError('Damaged training corpus')
    return raw


def build(a):
    files = [a.source / src / 'games.jsonl.gz' for src in SOURCES]
    seeds = sorted({str(json.loads(row)['seed']) for f in files for row in gzip.open(f, 'rt')})
    if len(seeds) != 1550: raise ValueError('Unexpected external deal count')
    groups = {seed:i for i,seed in enumerate(seeds)}
    rules = NativeRules(ROOT / 'arena/build/libjieqi_rules.so')
    accepted, tiers = set(), []
    a.work.mkdir(parents=True, exist_ok=True)
    raw = a.work / 'choices.bin'
    with raw.open('wb') as out, subprocess.Popen([a.tracer], stdin=subprocess.PIPE, stdout=out, text=True) as tracer:
        for tier, (source, player, weight) in enumerate(TIERS):
            counts = Counter()
            threshold = (256 if source == 0 else 128 if source == 1 else 80)
            for row in gzip.open(files[source], 'rt'):
                game = json.loads(row)
                seed = str(game['seed'])
                for side, board, pool, clock, ply, signature, label in positions(game, player, threshold, counts):
                    if (signature, label) in accepted:
                        counts['duplicate'] += 1
                        continue
                    quiet = [m for m in rules.legal_moves(board, side) if board[square(m[2:])] == '.']
                    if len(quiet) < 2: continue
                    if label not in quiet: raise ValueError('Teacher move failed independent referee')
                    accepted.add((signature, label))
                    tracer.stdin.write(f'{groups[seed]} {fold(seed)} {weight} {tier} {label}\n')
                    tracer.stdin.write(f'{fen(board,side,pool,clock,ply)}\n')
                    tracer.stdin.write(' '.join(quiet) + '\n')
                    counts['positions'] += 1
                    counts['choices'] += len(quiet)
            record = dict(source=SOURCES[source], player=player, weight=weight, subsample_threshold=threshold, **counts)
            tiers.append(record)
            print(record, flush=True)
        tracer.stdin.close()
        if tracer.wait(): raise ValueError('Native feature extraction failed')
    manifest = pack(raw,a.out/'choices')
    if restore(a.out/'choices') != raw.read_bytes(): raise ValueError('Unrestorable training set')
    info = dict(source_commit='331a6e612a038c4a04cf980f7b9482910fd50078', sources={s:sha(f.read_bytes()) for s,f in zip(SOURCES,files)},
                deals=[dict(seed=s,fold=fold(s)) for s in seeds], tiers=tiers,
                choice_sha256=manifest['sha256'], positions=len(accepted), distinct_decisions=len({s for s,_ in accepted}))
    (a.out/'dataset.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'research/external-data/jqe-202610')
    p.add_argument('--tracer',type=Path,default=ROOT/'.cache/policy2/tracer')
    p.add_argument('--work',type=Path,default=ROOT/'.cache/policy2')
    p.add_argument('--out',type=Path,default=HERE)
    build(p.parse_args())
