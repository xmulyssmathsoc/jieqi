"""Fit a declining UCI time horizon on previously completed development games."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ["native/dev-policy-50", "native/dev-pgo-50", "experiments/dev-stock-50",
           "experiments/dev-residual-50", "experiments/dev-mask-tuned-50"]
observations = []
inputs = {}
half_life = 15
discount = 0.5 ** (1 / half_life)
for folder in SOURCES:
    path = ROOT / folder / "games.jsonl"
    raw = path.read_bytes()
    inputs[f"{folder}/games.jsonl"] = hashlib.sha256(raw).hexdigest()
    for line in raw.splitlines():
        game = json.loads(line)
        if game["result"] is None:
            continue
        for side in (0, 1):
            turns = (game["plies"] + 1 - side) // 2
            for at in range(turns):
                remaining = turns - at
                target = (1 - discount ** remaining) / (1 - discount)
                observations.append((at, target))
# Exactly fit the integer form used by the searcher's clock manager.
by_turn = {}
for at, target in observations:
    stats = by_turn.setdefault(at, [0, 0.0, 0.0])
    stats[0] += 1
    stats[1] += target
    stats[2] += target**2
def loss(start, floor, decay):
    error = 0.0
    for at, (n, total, squares) in by_turn.items():
        pred = max(floor, start - at * decay // 10)
        error += squares - 2 * pred * total + n * pred**2
    return error / len(observations)
mse, start, floor, decay = min((loss(start, floor, decay), start, floor, decay)
    for start in range(12, 31) for floor in range(5, 14) for decay in range(1, 9))
model = {"options": {"TmMtg": start, "TmMtgMin": floor, "TmMtgDec": decay,
                     "TmInc": 100, "TmFall": 100}, "effective_horizon_half_life_turns": half_life,
         "positions": len(observations), "training_mse": mse, "constant_default_mse": loss(20, 20, 0),
         "inputs": inputs}
print(json.dumps(model, indent=2))
