"""Bootstrap a quantized value head from fresh AB selfplay, with deal-disjoint validation."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from selfplay.network import arrays, materialize, sha
from selfplay.records import games, board_text, POOL

META = np.dtype([("meta","<i4",6),("x","u1",768)])
EMPTY = re.compile(r"\.+")


def fen(row):
    b = board_text(row)
    ranks = "/".join(b[r:r+9] for r in range(81, -1, -9))
    ranks = EMPTY.sub(lambda m: str(len(m[0])), ranks)
    urn = "".join(letter + str(count) for letter, count in zip(POOL+POOL.lower(), row[2:14]) if count)
    return f"{ranks} {'b' if row[1] else 'w'} {urn or '-'} {row[19]} {row[17] // 2 + 1}"


def examples(shards, parent_digest):
    seen = set()
    fens, target, final, masks, paths = [], [], [], [], []
    stats = Counter()
    for directory in shards:
        config = json.loads((directory / "config.json").read_text())
        if config["net_sha256"] != parent_digest:
            raise ValueError("campaign did not play using this parent")
        for folder in sorted(directory.glob("shard-*")):
            meta = json.loads((folder / "games.json").read_text())
            compressed = (folder / "observations.bin.gz").read_bytes()
            if sha(compressed) != meta["compressed_sha256"]:
                raise ValueError("shard integrity check failed")
            paths.append(dict(shard=str(folder), sha256=sha(compressed)))
            for record, game in zip(meta["games"], games(gzip.decompress(compressed)), strict=True):
                deal = record["deal"]
                if deal in seen:
                    raise ValueError("duplicate deal")
                seen.add(deal)
                train = record["partition"] == "train"
                stats["train_deals" if train else "validation_deals"] += 1
                for ix, row in enumerate(game):
                    # Avoid in-check positions, best-move captures, forced mates, and
                    # the repeated initial board shared by all otherwise disjoint deals.
                    if ix < 3 or row[16] & 3 or abs(row[14]) >= 2400:
                        continue
                    p = float(expit(row[14] / 400))
                    wdl = (1 + row[15]) / 2
                    # Six plies later has the same player perspective. Roll through
                    # the terminal boundary using the actual observed game result.
                    later = float(expit(game[ix+6][14] / 400)) if ix+6 < len(game) else wdl
                    target.append(0.65 * p + 0.20 * later + 0.15 * wdl)
                    final.append(wdl)
                    masks.append(train)
                    fens.append(fen(row))
    return fens, np.asarray(target), np.asarray(final), np.asarray(masks), stats, paths


def extract(exe, network, fens):
    blocks = []
    for i in range(0, len(fens), 1024):
        p = subprocess.run([exe.resolve(), network.resolve()], input=("\n".join(fens[i:i+1024])+"\n").encode(),
                           stdout=subprocess.PIPE, check=True)
        blocks.append(np.frombuffer(p.stdout, dtype=META))
    records = np.concatenate(blocks)
    if len(records) != len(fens):
        raise ValueError("extractor returned unexpected position count")
    return records


def loss(y, cp):
    z = cp / 400
    return float(np.mean(np.logaddexp(0,z) - y*z))


def solve(features, cp, targets):
    # Parameter units are quantized bypass-weight steps. Demean each feature
    # to decouple the intercept from the means; apply a fixed L2 prior to slopes.
    mean = features.mean(axis=0)
    x = features - mean
    n, width = x.shape
    def objective(theta):
        z = cp/400 + x @ theta[:width] + theta[-1]
        loss = np.logaddexp(0, z).sum() - targets @ z
        grad = expit(z) - targets
        penalty = 0.12
        return (loss + penalty*(theta[:width] @ theta[:width]) + 100*theta[-1]**2,
                np.r_[x.T @ grad + 2*penalty*theta[:width], grad.sum() + 200*theta[-1]])
    result = minimize(objective, np.zeros(width+1), jac=True, method="L-BFGS-B",
                      options={"maxiter":800, "ftol":1e-11})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x[:-1], result.x[-1], mean


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "extractor", "out", "net-out"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--shards", required=True, type=Path, nargs="+")
    args = p.parse_args()
    raw = args.parent.read_bytes()
    fens, target, final, training, stats, sources = examples(args.shards, sha(raw))
    if len(set(training)) != 2:
        raise ValueError("need examples from both training and validation deals")
    data = extract(args.extractor, args.parent, fens)
    meta = data["meta"]
    bucket, cp = meta[:,0], meta[:,1].astype(float)
    # The AB bypass adds accumulator[15] * (9600/8128)/16 centipawns
    # before chess-material and no-capture-clock output scaling.
    factor = (9600 / 8128 / 16) * (935 + meta[:,4] * 93 // 5116) / 1024 * (218 - np.minimum(meta[:,5],120)) / 176
    x = data["x"].astype(float) * (factor[:,None] / 400)
    trained = {"schema":1, "parent_sha256":sha(raw), "rows":[], "bias":[]}
    priors=list(arrays(raw))
    for phase in (0,1):
        mask = training & (bucket//8 == phase)
        shift, intercept, mean = solve(x[mask], cp[mask], target[mask])
        # The same update is shared across eight sparsely populated material
        # stacks, retaining each original stack's learned parameters.
        for b in range(phase*8,phase*8+8):
            old_bias, old_matrix = priors[b]
            w = old_matrix[:,15,:].reshape(-1).astype(int)
            row = np.clip(w + np.rint(0.6*np.clip(shift,-18,18)).astype(int), -128,127)
            u = row-w
            sites = training & (bucket==b)
            local = sites if np.sum(sites)>=32 else mask
            # Recenter after int8 rounding and project the logit intercept
            # back into the native integer bias units.
            bias = int(old_bias[15])+round(float((0.6*intercept - x[local].mean(axis=0) @ u) * 400 / factor[local].mean()))
            trained["rows"].append(row.tolist())
            trained["bias"].append(bias)
    trained["network_sha256"]=materialize(args.parent,trained,args.net_out)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"head.json").write_text(json.dumps(trained,separators=(",",":"))+"\n")
    folds={}
    new_cp=extract(args.extractor,args.net_out,fens)["meta"][:,1]
    for name, mask in (("training",training),("validation",~training)):
        folds[name]={"positions":int(mask.sum()), "parent_mixed_ce":loss(target[mask],cp[mask]),
                     "student_mixed_ce":loss(target[mask],new_cp[mask]),
                     "parent_outcome_ce":loss(final[mask],cp[mask]), "student_outcome_ce":loss(final[mask],new_cp[mask]),
                     "mean_absolute_delta_cp":float(np.abs(new_cp[mask]-cp[mask]).mean())}
    report=dict(model=trained["network_sha256"],parent=sha(raw),extractor=sha(args.extractor.read_bytes()),
                counts=dict(stats),metrics=folds,datasets=sources)
    (args.out/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({**stats,"metrics":folds}),flush=True)


if __name__ == "__main__":
    main()
