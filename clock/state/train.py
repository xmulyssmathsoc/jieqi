"""Fit a board-conditioned effective time horizon and spare-clock calibration."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from policy import FEATURES, PublicPosition

ROOT=Path(__file__).resolve().parents[2]
old=json.loads((ROOT/"clock/time-policy.json").read_text())
previous="clock/fischer-5plus005/games.jsonl"
sources=[*old["inputs"],previous]
digests={}
X,Y,seed_ids,spare,original=[],[],[],[],[]
for name in sources:
    data=(ROOT/name).read_bytes()
    digests[name]=hashlib.sha256(data).hexdigest()
    for line in data.splitlines():
        row=json.loads(line)
        if row["result"] is None: continue
        n=row["plies"]
        final_reserve={}
        if name==previous:
            for i,move in enumerate(row["moves"]):
                final_reserve[i%2]=move["after_ns"]/1e6
        pos=PublicPosition()
        for i,move in enumerate(row["moves"]):
            turns=(n-i+1)//2
            X.append(pos.features())
            Y.append((1 - 0.5**(turns/15)) / (1 - 0.5**(1/15)))
            seed_ids.append(row["seed"])
            stock=old["options"]
            original.append(max(stock["TmMtgMin"], stock["TmMtg"]-(i//2)*stock["TmMtgDec"]//10))
            if name==previous and row["red" if i%2==0 else "black"]=="candidate":
                future_bank = move["before_ns"]/1e6 + turns*50
                spare.append(max(0, min(.5, (final_reserve[i%2]-100)/future_bank)))
            else:
                spare.append(float("nan"))
            pos.move(move["public"])
X,Y,spare,original=map(np.asarray,(X,Y,spare,original))
ids=np.asarray(seed_ids)
# Keep complete deals together, including all games from the same earlier benchmark.
folds=np.asarray([int.from_bytes(hashlib.sha256(("state-clock-fold/"+seed).encode()).digest()[:4],"big")%8 for seed in ids])
def fit(train, target, strength):
    valid=train & np.isfinite(target)
    features=X[valid]
    # Empty OLS folds and singular dimensions are handled by ridge regularisation.
    reg=np.eye(features.shape[1])*strength
    reg[0,0]=1e-6
    return np.linalg.solve(features.T@features+reg, features.T@target[valid])
def oof(target, strength):
    pred=np.zeros(len(X))
    for f in range(8):
        mask=folds!=f
        pred[~mask]=X[~mask]@fit(mask, target, strength)
    return pred
horizon_strength=50
spare_strength=75
p=oof(Y,horizon_strength)
q=oof(spare,spare_strength)
timed=np.isfinite(spare)
all_rows=np.repeat(True,len(X))
out=dict(features=FEATURES,horizon_weights=fit(all_rows,Y,horizon_strength).round(8).tolist(),
         spare_clock_weights=fit(all_rows,spare,spare_strength).round(8).tolist(),
         distinct_training_deals=len(set(seed_ids)),samples=len(X),timed_samples=int(timed.sum()),
         validation="Eight fixed hash-folds over unique deals; each paired game and every historical duplicate assigned together.",
         horizon_oof_mse=float(np.mean((p-Y)**2)),previous_horizon_mse=float(np.mean((original-Y)**2)),
         spare_oof_mse=float(np.mean((q[timed]-spare[timed])**2)),mean_spare=float(spare[timed].mean()),
         source_sha256=digests,calibration="min(max(predicted horizon, 6), 50) times (1 - spare), spare bounded [0, 0.25].")
print(json.dumps(out,indent=2))
