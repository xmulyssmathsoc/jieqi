"""Leave each whole physical deal out while fitting the remaining-horizon model."""
import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
model = json.loads((ROOT / "clock/time-policy.json").read_text())
games = collections.defaultdict(list)
for location, digest in model["inputs"].items():
    data = (ROOT / location).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"training input changed: {location}")
    for line in data.splitlines():
        game = json.loads(line)
        if game["result"] is not None:
            games[game["seed"]].append(game["plies"])


def statistics(lengths):
    by_turn = collections.defaultdict(lambda: [0, 0.0, 0.0])
    half_life = model["effective_horizon_half_life_turns"]
    for plies in lengths:
        for side in (0, 1):
            turns = (plies + 1 - side) // 2
            for turn in range(turns):
                target = (1 - 0.5 ** ((turns - turn)/half_life)) / (1 - 0.5 ** (1/half_life))
                values = by_turn[turn]
                values[0] += 1
                values[1] += target
                values[2] += target * target
    return by_turn


def squared_error(groups, params):
    start, floor, decay = params
    total = 0.0
    for turn, (n, summed, squares) in groups.items():
        pred = max(floor, start - turn * decay // 10)
        total += squares - 2 * pred * summed + n * pred ** 2
    return total


folds = []
for seed, held_out in sorted(games.items()):
    training = statistics([n for s, lengths in games.items() if s != seed for n in lengths])
    test = statistics(held_out)
    candidates = ((s, f, d) for s in range(12, 31) for f in range(5, 14) for d in range(1, 9))
    params = min(candidates, key=lambda v: squared_error(training, v))
    folds.append(dict(test_deal=seed, positions=sum(row[0] for row in test.values()), tm_parameters=params,
                      baseline_sse=squared_error(test, (20,20,0)), candidate_sse=squared_error(test, params)))
total = sum(f["positions"] for f in folds)
print(json.dumps(dict(method="Leave all games with one physical deal out; all opponent and color assignments for that deal remain together.",
           test_positions=total, fitted_horizon_mse=sum(f["candidate_sse"] for f in folds)/total,
           default_horizon_mse=sum(f["baseline_sse"] for f in folds)/total, folds=folds), indent=2))
