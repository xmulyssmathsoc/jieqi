"""Summarize actual search time by decision number for each player."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("folder", type=Path)
args = parser.parse_args()
rows = [json.loads(s) for s in (args.folder/"games.jsonl").read_text().splitlines()]
phase = defaultdict(list)
usage = defaultdict(list)
reserve = defaultdict(list)
for game in rows:
    used = {"candidate":0, "baseline":0}
    last_balance = {}
    for ply, move in enumerate(game["moves"]):
        player = game["red" if ply%2==0 else "black"]
        quarter = min(ply//20, 4)
        phase[player,quarter].append(move["elapsed_ns"]/1e6)
        used[player] += move["elapsed_ns"]/1e6
        last_balance[player] = move["after_ns"]/1e6
    for name,ms in used.items():
        if game["reason"]=="FLAG" and game[game["flag"]["side"]]==name:
            ms += game["flag"]["elapsed_ns"]/1e6
            last_balance[name] = 0
        usage[name].append(ms)
        if name in last_balance:
            reserve[name].append(last_balance[name])
out = {}
for p in ("candidate", "baseline"):
    out[p] = {"mean_game_search_ms":statistics.mean(usage[p]), "median_final_balance_ms":statistics.median(reserve[p]),
              "mean_ms_per_turn":{k:(statistics.mean(phase[p,i]) if phase[p,i] else None)
                               for i,k in enumerate(("1-10","11-20","21-30","31-40","41+"))}}
print(json.dumps(out,indent=2))
