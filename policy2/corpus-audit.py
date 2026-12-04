#!/usr/bin/env python3
"""Independently audit the external policy corpus and seed separation. No match actions leave this audit."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from statistics import median
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'arena/referee'))
from jieqi.setup import Setup

START = b'XXXXKXXXX.........' + b'.X.....X.' + b'X.X.X.X.X' + b'.'*18 + b'x.x.x.x.x' + b'.x.....x.' + b'.........' + b'xxxxkxxxx'
KIND = b'RNBACPrnbacp'
IDX = {ord(chr(97+i)):i for i in range(9)}
SQUARE = {f'{chr(97+i)}{j}':j*9+i for i in range(9) for j in range(10)}
HEAD_SEED = re.compile(rb'"seed"\s*:\s*"?(\d+)')
SPLIT = ('held','inner','fit')


def split(seed):
    b=sha256(f'jieqi-policy2-deal-v1/{seed}'.encode()).digest()[0]
    return 0 if b<38 else 1 if b<70 else 2


def hfile(path):
    return sha256(path.read_bytes()).hexdigest()


def trueboard(seed):
    return bytes(ord(p.code(reveal=True)) if p else 46 for p in Setup.from_seed(seed).board)


def quant(xs):
    if not xs:
        return None
    xs=sorted(xs)
    return dict(n=len(xs), min=xs[0], p10=xs[int((len(xs)-1)*.10)], median=median(xs),
                p90=xs[int((len(xs)-1)*.90)], max=xs[-1])


def local_seeds(external):
    groups=defaultdict(set)
    checks={}
    pub=ROOT/'research/data/jqe-formal'
    listfiles=list(pub.glob('*/games.jsonl.gz'))+list(ROOT.glob('**/games.jsonl'))+list((ROOT/'bandit/train').glob('*.jsonl.gz'))
    for f in sorted(listfiles):
        rel=str(f.relative_to(ROOT))
        if rel.startswith(('.cache/','.git/','policy2/')):
            continue
        cat='previous_public_corpus' if f.is_relative_to(pub) else ('bandit_training' if rel.startswith('bandit/') else 'recorded_matches')
        seeds=set()
        with (gzip.open if f.suffix=='.gz' else open)(f,'rb') as stream:
            for line in stream:
                # Audit only the seed in the JSON header. Do not decode game moves or outcomes.
                m=HEAD_SEED.search(line[:500])
                if m is None:
                    raise ValueError(f'no seed header: {rel}')
                seeds.add(int(m[1]))
        groups[cat].update(seeds)
        checks[rel]=dict(unique_deals=len(seeds),overlaps=len(seeds & external))
    for f in sorted((ROOT/'selfplay').glob('**/shard-*/games.json')):
        seeds={int(g['deal']) for g in json.loads(f.read_text())['games']}
        groups['native_selfplay_training'].update(seeds)
        checks[str(f.relative_to(ROOT))]=dict(unique_deals=len(seeds),overlaps=len(seeds & external))
    seen=set()
    for pat in ('**/manifest.json','**/design.json','**/*protocol.json','**/round.json'):
        for f in sorted(ROOT.glob(pat)):
            rel=str(f.relative_to(ROOT))
            if rel.startswith(('.git/','.cache/','policy2/','research/data/')) or rel in seen:
                continue
            seen.add(rel)
            d=json.loads(f.read_text())
            if not isinstance(d,dict):
                continue
            master=next((d.get(k) for k in ('seed','planned_seed','preset_seed','master_seed') if d.get(k) is not None),None)
            n=d.get('pairs')
            if master is None or not isinstance(n,int) or not str(master).isdigit():
                continue
            seeds={int.from_bytes(sha256(f'jieqi-pair-v1/{master}/{i}'.encode()).digest()[:8],'little') for i in range(n)}
            groups['scheduled_match_deals'].update(seeds)
            checks[rel]=dict(unique_deals=len(seeds),overlaps=len(seeds & external),derivation='jieqi-pair-v1')
    # This additional conditional role-study was registered in prose, without a top-level seed field.
    if (ROOT/'role/design.json').exists() and '50633' in (ROOT/'role/design.json').read_text():
        extra={int.from_bytes(sha256(f'jieqi-pair-v1/50633/{i}'.encode()).digest()[:8],'little') for i in range(50)}
        groups['scheduled_match_deals'].update(extra)
        checks['role/design.json (conditional 100 games)']=dict(unique_deals=50,overlaps=len(extra & external),derivation='jieqi-pair-v1')
    # These setup generators match for recorded upstream corpus and local external-referee games. The
    # native AB selfplay implementation uses another RNG; compare its numeric identifiers separately.
    known=set().union(*(v for k,v in groups.items() if k!='native_selfplay_training'))
    extern_boards={trueboard(s) for s in external}
    collisions=sum(trueboard(s) in extern_boards for s in known)
    return dict(categories={k:dict(unique_seeds=len(v),intersections=len(v&external)) for k,v in groups.items()},
                unique_project_seed_ids=len(set().union(*groups.values())),checked_files=checks,
                complete_board_checks_common_referee=len(known),matching_actual_boards=collisions,
                distinct_external_true_boards=len(extern_boards),
                native_selfplay_note='Different native setup RNG. Its numeric identifiers were compared; its hidden setup was not reconstructed.')


def group_metrics(groups):
    counts=Counter()
    for actions in groups:
        cnt=Counter(actions)
        n=sum(cnt.values()); counts['positions']+=1; counts['events']+=n
        if n>1:
            counts['repeated_positions']+=1; counts['events_at_repeated_positions']+=n
            counts['mode_frequency_on_repeats']+=max(cnt.values())
            if len(cnt)>1:
                counts['disagreeing_positions']+=1; counts['events_at_disagreeing_positions']+=n
            else:
                counts['unanimous_repeats']+=1
        counts['distinct_position_actions']+=len(cnt)
    c=dict(counts)
    c['disagree_fraction_of_repeated_positions']=counts['disagreeing_positions']/max(1,counts['repeated_positions'])
    c['modal_fraction_among_repeat_events']=counts['mode_frequency_on_repeats']/max(1,counts['events_at_repeated_positions'])
    return c


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--upstream',type=Path,default=ROOT/'research/external-data/jqe-202610')
    ap.add_argument('--out',type=Path,default=ROOT/'policy2/corpus-audit.json')
    args=ap.parse_args()
    upstream=args.upstream
    result_root=upstream/'results' if (upstream/'results').is_dir() else upstream
    if result_root == upstream:
        descriptors=json.loads((upstream/'sources.json').read_text())
        commits={row['url'].split('/')[5] for row in descriptors}
        if len(commits)!=1:
            raise ValueError('unmatched archive source commits')
        repo_head=commits.pop()
        for row in descriptors:
            if hfile(upstream/row['path'])!=row['sha256']:
                raise ValueError(('pinned archive mismatch',row['path']))
    else:
        repo_head=subprocess.run(['git','-C',str(upstream),'rev-parse','HEAD'],capture_output=True,text=True,check=True).stdout.strip()
    files=sorted((result_root/'exploiter').glob('*/games.jsonl.gz'))+sorted((result_root/'longclock').glob('*/games.jsonl.gz'))
    if len(files)!=6:
        raise ValueError('Expected six public source archives')
    summaries={}
    seen=defaultdict(list)
    seeds={}
    frequencies=Counter()
    fullgames=Counter()
    lowfiles=set()
    temporal=Counter()
    n_by_split=Counter()
    per_source_by_seed=[]
    for index,f in enumerate(files):
        name=f.parent.name
        summary_path=f.parent/'summary.json'
        if summary_path.exists():
            s=json.loads(summary_path.read_text())['args']
            options={k:s[k] for k in ('engine','movetime','tc','depth','nodes','hash','threads','seed','ponder','random_plies')}
            extra_source=summary_path
        else:
            options=dict(engine=['v015g=JQE v0.15g it014.jqn','abjchess=AB-JChess v0.2b'],tc='300+3',nodes=0,threads=8,hash=1024,seed=7711,ponder=False,random_plies=0)
            extra_source=f.parent.parent/'README.md'
        if options['nodes']==5000:
            lowfiles.add(index)
        pair_seeds={}
        trace_seeds={}
        duration=defaultdict(list)
        roles=Counter()
        reasons=Counter()
        bysplit=Counter()
        moves=Counter()
        plies=[]
        games=0
        rng=random.Random(options['seed'])
        with gzip.open(f,'rt') as stream:
            for line in stream:
                g=json.loads(line); sd=int(g['seed']); sidefold=split(sd); rng_index=g['pair']
                if sd not in seeds: seeds[sd]=len(seeds)
                sd_index=seeds[sd]
                seedlist=trace_seeds.setdefault(sd,[])
                seedlist.append((g['red'],g['black']))
                if rng_index in pair_seeds and pair_seeds[rng_index]!=sd: raise ValueError((name,'pair seed'))
                pair_seeds[rng_index]=sd
                actual=bytearray(trueboard(sd))
                board=bytearray(START)
                pools=[bytearray((2,2,2,2,2,5)*2) for _ in (0,1)]
                clock=0
                trajectory=sha256()
                games+=1; plies.append(len(g['moves'])); reasons[g['reason']]+=1
                for ply,m in enumerate(g['moves']):
                    side=ply%2; role=g['black' if side else 'red']
                    origin,dest=SQUARE[m['m'][:2]],SQUARE[m['m'][2:]]
                    action=origin*90+dest
                    # Canonical exact 5-field FEN without text compression: public board, moving side,
                    # that actor's remaining urn, halfmove and fullmove fields. ply encodes side+fullmove.
                    fen=bytes(board)+bytes(pools[side])+struct.pack('>HH',clock,ply)
                    seen[fen].append((sd_index,index,sidefold,action))
                    roles[role]+=1; moves['plies']+=1
                    if m.get('s') is not None:moves['scored']+=1
                    if m.get('rand'):moves['random']+=1
                    if m.get('t') is not None:duration[role].append(m['t'])
                    if m.get('r'):
                        observed=ord(m['r'].lower() if side else m['r'].upper())
                        if chr(board[origin]).upper()!='X' or observed!=actual[origin]:raise ValueError((name,'bad reveal',sd,ply))
                        for p in pools: p[KIND.index(observed)]-=1
                        board[origin]=observed
                    captured=m.get('c')
                    if bool(captured)!=(actual[dest]!=46): raise ValueError((name,'capture occupancy',sd,ply))
                    if captured:
                        victim=ord(captured.upper() if side else captured.lower())
                        if victim!=actual[dest]: raise ValueError((name,'capture identity',sd,ply))
                        if chr(board[dest]).upper()=='X': pools[side][KIND.index(victim)]-=1
                    clock=0 if actual[dest]!=46 else clock+1
                    board[dest],board[origin]=board[origin],46
                    actual[dest],actual[origin]=actual[origin],46
                    trajectory.update(m['m'].encode())
                if g['plies']!=len(g['moves']):raise ValueError('plies')
                fullgames[(sd,trajectory.digest())]+=1
                frequencies[sd]+=1; bysplit[SPLIT[sidefold]]+=1; n_by_split[SPLIT[sidefold]]+=1
                temporal[SPLIT[sidefold]]+=len(g['moves'])
        if any(sorted(matches)!=sorted([matches[0],matches[0][::-1]]) for matches in trace_seeds.values()):raise ValueError('Missing complete pair')
        if [rng.getrandbits(63) for _ in range(len(pair_seeds))]!=[pair_seeds[i] for i in range(len(pair_seeds))]:raise ValueError('book seed derivation')
        per_source_by_seed.append(set(trace_seeds))
        summaries[name]=dict(path='results/'+str(f.relative_to(result_root)),sha256=hfile(f),source_meta='results/'+str(extra_source.relative_to(result_root)),source_meta_sha256=hfile(extra_source),
                             settings=options,games=games,layouts=len(trace_seeds),roles=dict(roles),plies_per_game=quant(plies),terminal_reasons=dict(reasons),
                             moves=dict(moves),charged_ms_kind=('virtual node-based time (NodesTime=900)' if any('NodesTime=' in x for x in options['engine']) else 'elapsed wall time' if options['tc'] else 'not recorded'),charged_ms_by_role={k:quant(v) for k,v in duration.items()},game_counts_by_split=dict(bysplit))
    lowgroups=[]; deepgroups=[]; low_by_deal=[]; low_after_12=[]; cross_held_fit=Counter(); crossreg=Counter()
    for fen,events in seen.items():
        lo=[(sd,a) for sd,src,k,a in events if src in lowfiles]
        hi=[a for sd,src,k,a in events if src not in lowfiles]
        if lo:
            lowgroups.append([a for sd,a in lo])
            if int.from_bytes(fen[-2:],'big')>=12: low_after_12.append(lowgroups[-1])
            bydeal=defaultdict(list)
            for sd,a in lo:bydeal[sd].append(a)
            low_by_deal.extend(bydeal.values())
        if hi:deepgroups.append(hi)
        if lo and hi:
            crossreg['shared_fens']+=1
            popular=Counter(a for sd,a in lo)
            top={m for m,n in popular.items() if n==max(popular.values())}
            crossreg['clock_events_with_node_fen']+=len(hi)
            crossreg['clock_event_in_any_node_mode']+=sum(a in top for a in hi)
            crossreg['clock_event_in_any_node_label']+=sum(a in popular for a in hi)
        parts={k for sd,src,k,a in events}
        heldnum=sum(k==0 for sd,src,k,a in events)
        if heldnum:
            cross_held_fit['held_fens']+=1
            cross_held_fit['held_events']+=heldnum
            if 2 in parts:
                cross_held_fit['held_fens_seen_in_fit']+=1
                cross_held_fit['held_events_at_fens_also_in_fit']+=heldnum
    source_overlap={files[i].parent.name:{files[j].parent.name:len(x&y) for j,y in enumerate(per_source_by_seed)} for i,x in enumerate(per_source_by_seed)}
    report=dict(upstream='https://github.com/devinokeefe/jieqi',source_commit=repo_head,game='揭棋 / Jieqi (dark Xiangqi); publicly visible pieces and observer-private dark captures',
                sources=summaries,source_shared_deal_counts=source_overlap,distinct_deals=len(seeds),total_games=sum(frequencies.values()),games_per_deal_histogram=dict(Counter(frequencies.values())),
                score_record_note='s is the moving engine search score; t is charged milliseconds for clocked moves. E2 uses engine-reported virtual milliseconds (NodesTime=900); the long-clock run uses elapsed wall time. The 5,000-node files do not contain per-move time or exact visited nodes.',
                split={'rule':"SHA-256('jieqi-policy2-deal-v1/{decimal seed}').digest()[0]: <38 held, 38..69 inner, >=70 fit",
                       'deals':dict(Counter(SPLIT[split(sd)] for sd in seeds)),'games':dict(n_by_split),'events':dict(temporal),'held_and_fit_public_position_overlap':dict(cross_held_fit)},
                exact_coordinate_trajectory_duplicates_within_deals=sum(v-1 for v in fullgames.values()),
                duplicate_analysis={'all':group_metrics(([e[-1] for e in v] for v in seen.values())),'5000_nodes':group_metrics(lowgroups),'5000_nodes_ply12_onward':group_metrics(low_after_12),
                  '5000_nodes_same_deal_and_fen':group_metrics(low_by_deal),'clocked':group_metrics(deepgroups),'node_and_clocked_cross_reference':dict(crossreg)},
                project_seed_comparison=local_seeds(set(seeds)),limitations=['A shared public FEN lacks move/repetition history. Its labels may differ legitimately. Repeated labels and identical games on a fixed deal are correlated.','Node limits apply to completed searches at the recorded settings, not measured exact wall times or guaranteed exact node counts on every move.','The historical AB-JChess player in the long-clock archive was v0.2b, not the current opponent release.'])
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('distinct_deals','total_games','games_per_deal_histogram','split','duplicate_analysis')},ensure_ascii=False))
    print('seed comparisons',report['project_seed_comparison']['categories'])


if __name__=='__main__':
    main()
