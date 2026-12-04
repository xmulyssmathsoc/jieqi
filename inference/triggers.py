"""Validate actual emitted weights against each player's observer history and report time usage."""
import json
from pathlib import Path
from statistics import mean, median
import sys
from player import state


def main():
    src=Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent/"confirm-50"
    hits, eligible, nc, nb, games, chosen_dark = 0,0,0,0,0,0
    responses, used, idle, reference = [],[],[],[]
    for line in (src/"games.jsonl").read_text().splitlines():
        game=json.loads(line)
        hist=[[],[]]
        this_game=0
        for ply,event in enumerate(game["moves"]):
            who=ply%2
            candidate = game["red" if not who else "black"] == "candidate"
            weights=event.get("inferred_root_weights")
            if candidate:
                nc+=1
                obs=state(hist[who])
                eligible+=obs is not None
                responses.append(event["ms"])
                if weights:
                    if obs is None: raise ValueError("inference active on inapplicable observation")
                    counts=obs[-1]
                    if any((w==0)!=(n==0) for w,n in zip(weights,counts)): raise ValueError("invalid support")
                    if abs(sum(weights)-(sum(counts)-1)*1024) > 3: raise ValueError("normalization mismatch")
                    used.append(event["ms"])
                    chosen_dark += len(event['public']) == 5
                    hits+=1
                    this_game+=1
                else:
                    idle.append(event["ms"])
            else:
                if weights: raise ValueError("baseline activated the candidate feature")
                nb+=1
                reference.append(event["ms"])
            hist[who].append(event["public"]+event["capturer_only"])
            hist[1-who].append(event["public"])
        games += this_game>0
    def stats(xs):
        s=sorted(xs)
        if not s: return {}
        return {"moves":len(s),"median_ms":median(s),"mean_ms":round(mean(s),2),
                "p95_ms":s[(95*len(s)-1)//100],"max_ms":s[-1],"over_50_ms":sum(x>50 for x in s)}
    out=dict(triggered_moves=hits,triggered_moves_choosing_dark=chosen_dark,eligible_moves=eligible,games_with_trigger=games,candidate_moves=nc,baseline_moves=nb,
             all_candidate=stats(responses),candidate_triggered=stats(used),candidate_other=stats(idle),all_baseline=stats(reference))
    if not hits: raise ValueError("no effective inference actions")
    (src/"triggers.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out))


if __name__=="__main__": main()
