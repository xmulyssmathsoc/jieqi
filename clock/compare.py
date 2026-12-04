"""Compare two completed arms on identical deals, bootstrapping whole duplicate pairs."""
import argparse
import json
from pathlib import Path
import random
import statistics


def read(folder):
    cfg=json.loads((folder/"manifest.json").read_text())
    rows=[json.loads(s) for s in (folder/"games.jsonl").read_text().splitlines()]
    if len(rows)!=2*cfg["pairs"] or any(g["result"] is None for g in rows):
        raise ValueError(f"missing valid games in {folder}")
    mapping={(g["pair"],g["red"]):g for g in rows}
    if len(rows)!=len(mapping):
        raise ValueError(f"duplicate games in {folder}")
    return cfg,mapping

def compare(left,right):
    a,a_games=read(left)
    b,b_games=read(right)
    for key in ("seed","pairs","initial_ms","increment_ms","nnue","threads","hash_mb","referee_sha256","runner_sha256"):
        if a[key]!=b[key]:
            raise ValueError(f"different {key} across arms")
    if a["baseline"]["sha256"] != b["baseline"]["sha256"] or a["baseline"]["options"] != b["baseline"]["options"]:
        raise ValueError("different baseline engines, weights or options")
    if set(a_games)!=set(b_games):
        raise ValueError("different color assignments")
    contrast=[]
    better=worse=equal=0
    for pair in range(a["pairs"]):
        delta=0
        for red in ("candidate","baseline"):
            l=a_games[(pair,red)]; r=b_games[(pair,red)]
            if l["seed"]!=r["seed"]:
                raise ValueError("physical deal mismatch")
            diff=int(r["winner"]=="candidate")-int(l["winner"]=="candidate")
            delta+=diff
            better+=int(diff>0);worse+=int(diff<0);equal+=int(diff==0)
        contrast.append(delta/2)
    rng=random.Random(20261204)
    n=len(contrast)
    values=sorted(sum(rng.choices(contrast,k=n))/n for _ in range(20000))
    return dict(left=str(left),right=str(right),comparable_games=2*n,paired_deals=n,
                right_minus_left_outright_win_rate=statistics.mean(contrast),
                paired_bootstrap_95=[values[499],values[19499]],
                right_gained_win_games=better,right_lost_win_games=worse,unchanged_win_indicator=equal)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("left",type=Path);p.add_argument("right",type=Path)
    args=p.parse_args()
    print(json.dumps(compare(args.left,args.right),indent=2))
