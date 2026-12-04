#!/usr/bin/env python3
"""Replay additional official JQE records and compare complete hidden deals with the original corpus."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'arena'/'referee'))
from jieqi.native import GameStatus, NativeGame, NativeRules
from jieqi.setup import Color, Piece, Setup, square
from fetch_jqe import BATCH

RESULT = {GameStatus.RED_LOSES:0., GameStatus.DRAW:.5, GameStatus.BLACK_LOSES:1.}


def fingerprint(seed):
    setup = Setup.from_seed(int(seed))
    layout = ''.join(piece.code(reveal=True) if piece else '.' for piece in setup.board)
    return hashlib.sha256(layout.encode()).hexdigest()


def replay(record, rules):
    truth = list(Setup.from_seed(int(record['seed'])).board)
    public = ''.join(piece.code() if piece else '.' for piece in truth)
    captures = 0
    labels = 0
    with NativeGame(rules,public,Color.RED) as game:
        for ply, event in enumerate(record['moves']):
            origin, target = square(event['m'][:2]), square(event['m'][2:])
            mover, victim = truth[origin], truth[target]
            side = Color.BLACK if ply%2 else Color.RED
            if not mover or mover.color != side:
                raise ValueError('incorrect side')
            reveal = mover.kind if mover.hidden else None
            if event['r'] != (reveal.value if reveal else None):
                raise ValueError('incorrect reveal')
            if event['c'] != (victim.kind.value if victim else None):
                raise ValueError('incorrect captured identity')
            game.advance(event['m'],reveal)
            truth[origin],truth[target] = None,Piece(side,mover.kind,False)
            captures += int(bool(victim and victim.hidden))
            labels += int(event.get('s') is not None)
        status = game.snapshot().status
        if (status.name != record['reason'] or RESULT.get(status) != record['result']
                or len(record['moves']) != record['plies']):
            raise ValueError(f'incorrect result {status.name} {record["reason"]}')
    return captures, labels


def main():
    data = HERE/'jqe-202610'
    for source in json.loads((data/'sources.json').read_text()):
        raw = (data/source['path']).read_bytes()
        if len(raw)!=source['bytes'] or hashlib.sha256(raw).hexdigest()!=source['sha256']:
            raise ValueError(f'source mismatch {source["path"]}')
    old_ids = set()
    for path in (ROOT/'research'/'data'/'jqe-formal').glob('*/games.jsonl.gz'):
        old_ids.update(json.loads(line)['seed'] for line in gzip.open(path,'rt'))
    old_layouts = {fingerprint(seed) for seed in old_ids}
    rules = NativeRules(ROOT/'arena'/'build'/'libjieqi_rules.so')
    new_ids, new_layouts, trajectories = set(),set(),set()
    report = []
    for group in BATCH:
        records = [json.loads(line) for line in gzip.open(data/group/'games.jsonl.gz','rt')]
        ids = {r['seed'] for r in records}
        layouts = {fingerprint(k) for k in ids}
        if ids & old_ids or layouts & old_layouts:
            raise ValueError('overlap with original training corpus')
        pairs = defaultdict(list)
        reasons = Counter()
        totals = Counter()
        group_games = set()
        for g in records:
            pairs[(g['pair'],g['seed'])].append((g['red'],g['black']))
            hidden, labels = replay(g,rules)
            totals.update(games=1,plies=g['plies'],verified_hidden_captures=hidden,scored_plies=labels)
            reasons[g['reason']] += 1
            track = (g['seed'],tuple((m['m'],m['r'],m['c']) for m in g['moves']))
            group_games.add(hashlib.sha256(repr(track).encode()).hexdigest())
        if not all(len(v)==2 and v[0]==tuple(reversed(v[1])) for v in pairs.values()):
            raise ValueError('color pair integrity failed')
        group_summary = dict(group=group,**totals,deal_ids=len(ids),unique_layouts=len(layouts),
                             first_seen_layouts=len(layouts-new_layouts),unique_trajectories=len(group_games),
                             fresh_trajectories=len(group_games-trajectories),reasons=dict(reasons))
        report.append(group_summary)
        new_ids.update(ids)
        new_layouts.update(layouts)
        trajectories.update(group_games)
        print(group_summary,flush=True)
    summary = {'referee_sha256':hashlib.sha256((ROOT/'arena'/'build'/'libjieqi_rules.so').read_bytes()).hexdigest(),
               'previous_distinct_deals':len(old_layouts),'added_distinct_seed_ids':len(new_ids),
               'added_distinct_layouts':len(new_layouts),'overlapping_complete_layouts':len(old_layouts&new_layouts),
               'unique_seed_and_move_trajectories':len(trajectories),'groups':report}
    for key in ('games','plies','verified_hidden_captures','scored_plies'):
        summary[key] = sum(r[key] for r in report)
    (data/'audit.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    main()
