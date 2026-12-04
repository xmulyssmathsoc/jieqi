"""Cross-fit a color-only selector using explicitly allowlisted development pairs."""
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DESIGN = json.loads((HERE/'design.json').read_text())
BASE_HASH = 'd8fe404465f096f58087323e6a0182b509d321c5b9bc2df0709cba76c689d60d'
NET = '.cache/AB-JChess-20261127/abjchess-20261127.nnue'
BASE = '.cache/AB-JChess-20261127/abjchess-android-x86_64'
EXTRA = {
    'inference':['inference/player.py','inference/extract.py','inference/result.json',
                 '.cache/action-belief/bin/abjchess-x86-64-avx512icl','.cache/action-belief/bin/abjchess-20261127.nnue'],
    'warmstart':['.cache/warmstart/bin/abjchess-x86-64-avx512icl','.cache/warmstart/bin/abjchess-20261127.nnue','.cache/warmstart/opening.tt'],
    'book':['book/play.py','book/policy.py','book/v2/policy.jsonl','.cache/native-abj-policy/bin/abjchess-x86-64-avx512icl'],
    'calibration':['calibration/scale.json',BASE],
}


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def save(name,data):
    (HERE/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def identities(cfg, name):
    c = cfg['candidate']
    exe = Path(c['path'])
    if digest(exe) != c['sha256']['engine']:
        raise ValueError((name,'changed executable'))
    paths = set(EXTRA.get(name,[])) | {NET, str(exe.relative_to(ROOT))}
    options = dict(c['options'])
    for key in list(options):
        if key.startswith('EvalFile'):
            path = Path(options[key])
            if key not in c['sha256'] or c['sha256'][key] != digest(path):
                raise ValueError((name,key))
            options[key] = str(path.relative_to(ROOT))
            paths.add(options[key])
    return dict(executable=str(exe.relative_to(ROOT)),options=options,
                dependencies={k:digest(ROOT/k) for k in sorted(paths)})


def load():
    sources,backend, observations = {},{},[]
    for name,runs in DESIGN['sources'].items():
        for run in runs:
            d = ROOT/run
            cfg = json.loads((d/'manifest.json').read_text())
            official = cfg['baseline']
            if (cfg['go'],cfg['threads'],cfg['hash_mb'],cfg['ponder'],official['sha256']['engine']) != ('movetime 50',1,16,False,BASE_HASH):
                raise ValueError(run)
            if set(official['options']) - {'EvalFile'} or (official['options'] and official['sha256']['EvalFile'] != digest(ROOT/NET)):
                raise ValueError((run,'unexpected baseline'))
            spec=identities(cfg,name)
            if name in backend and spec!=backend[name]:
                raise ValueError((name,'changed between races'))
            backend[name]=spec
            groups=defaultdict(dict)
            for line in (d/'games.jsonl').open():
                row=json.loads(line)
                pair, seed=row['pair'],row['seed']
                expected=int.from_bytes(sha256(f"jieqi-pair-v1/{cfg['seed']}/{pair}".encode()).digest()[:8],'little')
                side='red' if row['red']=='candidate' else 'black'
                if int(seed)!=expected or row['result'] is None or side in groups[seed] or not 0<=pair<cfg['pairs']:
                    raise ValueError((run,pair))
                # A draw has zero weight in the user's raw-win criterion.
                groups[seed][side]=int(row['winner']=='candidate')
                groups[seed]['pair']=pair
            if len(groups)!=cfg['pairs'] or any(set(v)!={'red','black','pair'} for v in groups.values()):
                raise ValueError((run,'incomplete'))
            sources[run] = dict(games_sha256=digest(d/'games.jsonl'),manifest_sha256=digest(d/'manifest.json'),pairs=len(groups))
            for seed,v in groups.items():
                fold=int.from_bytes(sha256(('role-fold-v1/'+seed).encode()).digest()[:8],'big')%4
                observations.append(dict(backend=name,league=cfg['seed'],seed=seed,fold=fold,source=run,**v))
    save('sources.json',sources)
    save('backends.json',backend)
    with (HERE/'pairs.jsonl').open('w') as f:
        for row in observations:
            print(json.dumps(row,separators=(',',':')),file=f)
    return observations


class Panel:
    def __init__(self,rows):
        self.names = sorted({r['backend'] for r in rows})
        seeds=sorted({r['seed'] for r in rows})
        ix={s:i for i,s in enumerate(seeds)}
        self.g=np.array([ix[r['seed']] for r in rows])
        self.k=np.array([self.names.index(r['backend']) for r in rows])
        self.fold=np.array([r['fold'] for r in rows])
        self.y=np.array([[r['red'],r['black']] for r in rows])
        self.mean=self.y.mean(axis=1)
        self.half=(self.y[:,0]-self.y[:,1])/2
        self.strata=defaultdict(set)
        for r in rows:
            self.strata[r['league']].add(ix[r['seed']])
        self.strata=[np.array(sorted(s)) for s in self.strata.values()]
        self.n=len(seeds)

    def fit(self,w):
        group=lambda x: np.bincount(self.k,x,minlength=len(self.names))
        deck=lambda x: np.bincount(self.g,x,minlength=self.n)
        n=group(w)
        grand=np.average(self.mean,weights=w)
        intercept=(group(self.mean*w)+24*grand)/(n+24)
        role=np.zeros(len(n))
        d=np.zeros(self.n)
        overall=np.average(self.half,weights=w)
        nd=deck(w)
        for _ in range(12):
            role=group(w*(self.half-overall-d[self.g]))/(n+48)
            d=deck(w*(self.half-overall-role[self.k]))/(nd+2)
            overall=np.average(self.half-role[self.k]-d[self.g],weights=w)
        red=intercept+overall+role
        black=intercept-overall-role
        return np.argmax(intercept),np.argmax(red),np.argmax(black),intercept,red,black,d

    def cv(self,w,detail=False):
        gains=[]
        reports=[]
        for fold in range(4):
            a,r,b,*_=self.fit(w*(self.fold!=fold))
            vw=w*(self.fold==fold)
            def held(k,s):
                weights=vw*(self.k==k)
                return (np.average(self.y[:,s],weights=weights) if weights.sum()>0 else float('nan'))
            single=(held(a,0)+held(a,1))/2
            combo=(held(r,0)+held(b,1))/2
            gains.append(combo-single)
            if detail:
                reports.append(dict(fold=fold,single=self.names[a],red=self.names[r],black=self.names[b],
                                    single_win_rate=single,routed_win_rate=combo,difference=gains[-1]))
        return np.mean(gains),reports

    def run(self):
        w=np.ones(len(self.k))
        a,r,b,center,red,black,decks=self.fit(w)
        gain,folds=self.cv(w,True)
        rng=np.random.default_rng(50633)
        boots=[]
        for _ in range(1000):
            weights=np.zeros(self.n)
            for group in self.strata:
                weights[group]=rng.multinomial(len(group),np.ones(len(group))/len(group))
            val,_=self.cv(weights[self.g])
            if np.isfinite(val):
                boots.append(val)
        ci=np.quantile(boots,[.025,.975]).tolist()
        counts=[dict(backend=name,pairs=int((self.k==i).sum()),
                     red_raw=float(self.y[self.k==i,0].mean()),black_raw=float(self.y[self.k==i,1].mean()),
                     raw_pair_mean=float(self.mean[self.k==i].mean()),
                     shared_deal_color_adjustment=float(decks[self.g[self.k==i]].mean()),
                     fitted_red=float(red[i]),fitted_black=float(black[i]),fitted_pooled=float(center[i]))
                for i,name in enumerate(self.names)]
        return dict(layouts=self.n,observed_pairs=len(w),candidates=counts,single=self.names[a],
                    red=self.names[r],black=self.names[b],out_of_fold_gain=gain,folds=folds,
                    bootstrap_ci95=ci,valid_bootstraps=len(boots),strictly_positive_folds=int(sum(x['difference']>1e-10 for x in folds)),
                    qualifies=bool(r!=b and gain>0 and sum(x['difference']>1e-10 for x in folds)>=3))


def main():
    rows=load()
    primary=Panel(rows).run()
    matched=Panel([r for r in rows if r['backend'] in ('depth','composed') and r['league']==78460117]).run()
    eligible=primary if primary['qualifies'] else matched if matched['qualifies'] else None
    report=dict(primary=primary,matched=matched,selected=None if eligible is None else {'red':eligible['red'],'black':eligible['black']})
    save('analysis.json',report)
    for tag,v in [('primary',primary),('matched',matched)]:
        print(tag,{k:v[k] for k in ('layouts','observed_pairs','single','red','black','out_of_fold_gain','strictly_positive_folds','bootstrap_ci95','qualifies')})
    print('selected',report['selected'])


if __name__=='__main__':
    main()
