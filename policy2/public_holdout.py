#!/usr/bin/env python3
"""Measure the frozen quiet policy on strictly unseen public boards in its external corpus."""
import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import sys
import tempfile

for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[variable]='1'
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
import dataset
from policy2.train import BASE, Corpus, DIM, compile_kernel

def public_key(side,board):
    return (b'w' if side==dataset.Color.RED else b'b')+board.encode('ascii')


def mirror_key(key):
    flipped=b''.join(key[i:i+9][::-1] for i in range(1,91,9))
    return key[:1]+min(key[1:],flipped)


def source_boards(files):
    """All raw ply positions from training deals, including excluded actions and mirrored boards."""
    known=set()
    for f in files:
        with gzip.open(f,'rt') as stream:
            for line in stream:
                game=json.loads(line)
                if dataset.fold(game['seed'])==2:
                    continue
                board=list(dataset.START)
                for ply,event in enumerate(game['moves']):
                    side=dataset.Color.BLACK if ply%2 else dataset.Color.RED
                    known.add(mirror_key(public_key(side,''.join(board))))
                    src,dst=dataset.SQUARE[event['m'][:2]],dataset.SQUARE[event['m'][2:]]
                    moving=board[src]
                    if event['r']:
                        moving=event['r'].lower() if ply%2 else event['r'].upper()
                    board[src],board[dst]='.',moving
    return known


def recreate(manifest,files,groups):
    """Repeat extraction and verify the entire six-column header of each packed feature group."""
    rules=dataset.NativeRules(ROOT/'arena/build/libjieqi_rules.so')
    row_by_seed={d['seed']:i for i,d in enumerate(manifest['deals'])}
    seen_training=set()
    accepted=set()
    held_rows=[]
    tier_counts=[]
    row=0
    for tier,(source,player,weight) in enumerate(dataset.TIERS):
        counts=Counter()
        threshold=256 if source==0 else 128 if source==1 else 80
        with gzip.open(files[source],'rt') as stream:
            for line in stream:
                game=json.loads(line)
                seed=str(game['seed'])
                group=row_by_seed[seed]
                fold=dataset.fold(seed)
                for side,board,_,_,ply,signature,label in dataset.positions(game,player,threshold,counts):
                    if (signature,label) in accepted:
                        counts['duplicate']+=1
                        continue
                    quiet=[m for m in rules.legal_moves(board,side) if board[dataset.square(m[2:])]=='.']
                    if len(quiet)<2:
                        continue
                    # Maskfish's encoded move equals source + (destination << 7).
                    quiet.sort(key=lambda m: (dataset.SQUARE[m[2:]]<<7) | dataset.SQUARE[m[:2]])
                    header=(group,fold,weight,tier,len(quiet),quiet.index(label))
                    if tuple(groups[row])!=header:
                        raise ValueError(('packed header mismatch',row,header,groups[row].tolist()))
                    accepted.add((signature,label))
                    key=public_key(side,board)
                    if fold==2:
                        held_rows.append((row,ply,key))
                    else:
                        seen_training.add(key)
                    row+=1
                    counts['positions']+=1
                    counts['choices']+=len(quiet)
        meta=dict(source=dataset.SOURCES[source],player=player,weight=weight,subsample_threshold=threshold,**counts)
        if meta!=manifest['tiers'][tier]:
            raise ValueError(('tier count mismatch',tier,meta,manifest['tiers'][tier]))
        tier_counts.append(meta)
    if row!=len(groups) or len(accepted)!=manifest['positions']:
        raise ValueError('incomplete reconstruction')
    return seen_training,held_rows,tier_counts


def verify_metrics(reference,trial):
    for key in ('equal_group','quality_weighted'):
        for name,v in reference[key].items():
            if not np.isclose(trial[key][name],v,rtol=1e-11,atol=1e-11):
                raise ValueError(('frozen reference mismatch',key,name))
    for original,new in zip(reference['by_teacher'],trial['by_teacher']):
        if any(not np.isclose(v,new[k],rtol=1e-11,atol=1e-11) for k,v in original.items()):
            raise ValueError('teacher reference mismatch')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'research/external-data/jqe-202610')
    p.add_argument('--out',type=Path,default=HERE/'public-holdout.json')
    a=p.parse_args()
    manifest=json.loads((HERE/'dataset.json').read_text())
    frozen=json.loads((HERE/'weights.json').read_text())
    files=[a.source/s/'games.jsonl.gz' for s in dataset.SOURCES]
    for s,f in zip(dataset.SOURCES,files):
        if dataset.sha(f.read_bytes())!=manifest['sources'][s]:
            raise ValueError(('external source mismatch',s))
    if frozen['base_sha256']!=dataset.sha(BASE.read_bytes()) or frozen['source_sha256']!=dataset.sha((HERE/'dataset.json').read_bytes()):
        raise ValueError('frozen model input mismatch')
    raw=dataset.restore(HERE/'choices')
    if dataset.sha(raw)!=frozen['input_sha256']:
        raise ValueError('frozen packed choices mismatch')
    parent=np.zeros(DIM,dtype='f8')
    parent[:2248]=np.asarray(json.loads(BASE.read_text())['weights'])/256
    model=np.asarray(frozen['weights'],dtype='f8')/frozen['scale']
    with tempfile.TemporaryDirectory() as temp:
        # Build the same kernel from packaged source; no fitted parameter is touched.
        lib=Path(temp)/'objective.so'
        compile_kernel(lib)
        ds=Corpus(raw,lib)
        del raw
        try:
            known,held,tiers=recreate(manifest,files,ds.groups)
            broad=source_boards(files)
            names=('all_held','ply12','unseen_public','unseen_public_ply12','unseen_all_training_plies_either_mirror','unseen_all_training_plies_either_mirror_ply12')
            masks={name:np.zeros(len(ds.fold),bool) for name in names}
            distinct={name:set() for name in names}
            for row,ply,key in held:
                original=key not in known
                strict=mirror_key(key) not in broad
                if strict and not original:raise ValueError('stricter mask is not nested')
                for name,keep in zip(names,(True,ply>=12,original,original and ply>=12,strict,strict and ply>=12)):
                    if keep:
                        masks[name][row]=True
                        distinct[name].add(key)
            results={}
            for name,mask in masks.items():
                v1=ds.evaluate(parent,mask)
                v2=ds.evaluate(model,mask)
                if name=='all_held':
                    verify_metrics(frozen['v1_held'],v1)
                    verify_metrics(frozen['model_held'],v2)
                ws=ds.quality(mask)
                results[name]=dict(rows=int(mask.sum()),distinct_exact_public_boards=len(distinct[name]),
                                   distinct_held_deals=int(np.unique(ds.groups[mask,0]).size),
                                   mask_sha256=dataset.sha(np.packbits(mask,bitorder='little').tobytes()),
                                   family_sample_weight_per_row=[float(ws[mask&(ds.family==i)][0]) for i in range(6)],
                                   v1=v1,frozen_model=v2,
                                   quality_weighted_delta={k:float(v2['quality_weighted'][k]-v1['quality_weighted'][k]) for k in ('nll','top1_including_ties','mrr')})
        finally:
            ds.close()
    report=dict(purpose='Post-freeze diagnostic on external teacher choices. No official match histories, fitting or model selection.',
                public_key='Exact visible 90-square occupancy and side to move; excludes deal id, action, private captured identities, move counters and history.',
                unseen_public='Held board absent among all accepted fit+inner examples across every source and teacher, independently of the label.',
                unseen_all_training_plies_either_mirror='Held board and horizontal reflection both absent from every raw fit+inner position, including captures, forced moves and examples discarded during extraction.',
                ply12='Zero-based pre-move ply >=12, i.e. at least 12 completed half moves.',
                prior_model_sha256=dataset.sha(BASE.read_bytes()),evaluated_weights_sha256=dataset.sha((HERE/'weights.json').read_bytes()),choices_sha256=manifest['choice_sha256'],
                source_manifest_sha256=dataset.sha((HERE/'dataset.json').read_bytes()),matched_packed_headers=manifest['positions'],matched_extraction_tiers=tiers,
                training_accepted_distinct_public_boards=len(known),all_raw_training_distinct_mirror_board_keys=len(broad),
                teacher_order=frozen['quality_source_order'],teacher_mass=frozen['family_mass'],
                top1_note='A tied highest score counts as top1, matching train.Corpus.evaluate. NLL is natural logarithmic loss.',
                results=results)
    a.out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:{'rows':v['rows'],'delta':v['quality_weighted_delta']} for k,v in results.items()}))


if __name__=='__main__':
    main()
