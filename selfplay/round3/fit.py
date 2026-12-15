"""Fit a native output correction to paired search-depth changes and played-game outcomes."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from selfplay.generate import digest
from selfplay.round2.fit import dataset
from selfplay.train import extract
from model.distill.restore import materialize, patch_output
from challengers.compression.student import Hnn

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "model/distill"))
from model.distill.depth_gap import latent, load_labels
from model.distill.fit import forward


def load_public(archive):
    short_path = ROOT / "model/distill/labels/teacher.jsonl"
    deep_path = ROOT / "model/distill/deep-labels/teacher.jsonl"
    fens_path = ROOT / "research/data/teacher-inputs.fen.gz"
    expected = json.loads((ROOT / "research/data/distill-activations/manifest.json").read_text())
    if digest(archive) != next(entry["sha256"] for entry in expected["files"] if entry["name"] == "full.npz"):
        raise ValueError("wrong public activations")
    short, deep = (load_labels(path) for path in (short_path, deep_path))
    with gzip.open(fens_path, "rt") as src:
        fens = src.read().splitlines()
    if any(short[i]["fen"] != deep[i]["fen"] or deep[i]["fen"] != fens[i] for i in deep):
        raise ValueError("deep and shallow records must match published activations by position")
    ix = np.array(sorted(i for i in deep if short[i]["type"] == deep[i]["type"] == "cp"
                         and max(abs(short[i]["score"]), abs(deep[i]["score"])) < 2500))
    with np.load(archive) as data:
        meta, fc1, train = (data[k][ix] for k in ("meta", "y", "train"))
    scores = np.array([[short[i]["score"], deep[i]["score"]] for i in ix])
    files = {str(p.relative_to(ROOT)): digest(p) for p in (short_path, deep_path, fens_path)}
    files["full.npz"] = digest(archive)
    return meta, fc1, train, scores, files


def train_stack(features, scale, weights, reference_cp, target, cfg):
    center = np.average(features, axis=0, weights=weights)
    # Coefficients are integer output-weight steps. The centered intercept is
    # parameterized as a logit shift at the average native output scale.
    avg_scale = np.average(scale, weights=weights)
    design = np.column_stack([(features-center)*scale[:, None]/cfg["score_to_logit_cp"], scale/avg_scale])
    original = reference_cp/cfg["score_to_logit_cp"]
    penalty = np.r_[np.full(features.shape[1], cfg["slope_l2"]), cfg["intercept_l2"]]

    def objective(theta):
        z = original + design @ theta
        return (weights @ (np.logaddexp(0, z) - target*z) + penalty @ (theta*theta),
                design.T @ (weights * (expit(z)-target)) + 2*penalty*theta)

    fit = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B",
                   options={"maxiter": 1600, "ftol": 1e-13})
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x[:-1], fit.x[-1]*cfg["score_to_logit_cp"]/avg_scale, center


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def run(args):
    cfg = json.loads((OUT / "plan.json").read_text())
    model = Hnn(args.base)
    if digest(args.base) != cfg["parent_sha256"]:
        raise ValueError("incorrect parent")
    pmeta, pfc1, ptrain, scores, sources = load_public(args.public_activations)
    r2 = ROOT / "selfplay/round2"
    fens, rows, shards, deals = dataset(r2 / "shards", r2 / "probes")
    observations = extract(args.extractor, args.base, fens)
    meta = np.vstack([pmeta, observations["meta"]])
    fc1 = np.empty((len(meta),16), dtype="i4")
    fc1[:len(pmeta)] = pfc1
    for b in range(16):
        local = observations["meta"][:, 0] == b
        fc1[len(pmeta):][local] = (observations["x"][local].astype(float) @
                                  model.heads[b].astype(float).T + model.bias[b]).astype("i4")
    # Each source can supply a distinct supervision term for a position.
    self_ix = np.arange(len(rows)) + len(pmeta)
    probed = np.isfinite(rows[:,6]) & (np.abs(logit(rows[:,5])) < 6.25) & (np.abs(logit(rows[:,6])) < 6.25)
    ids = np.r_[np.arange(len(pmeta)), self_ix[probed], self_ix]
    unit = cfg["score_to_logit_cp"]
    game_ref = logit(rows[:, 3])*unit
    shallow = np.r_[scores[:,0], logit(rows[probed, 5])*unit]
    deep = np.r_[scores[:,1], logit(rows[probed, 6])*unit]
    bound = cfg["depth_gap_clip_cp"]
    target = np.r_[expit((shallow + np.clip(deep-shallow, -bound, bound))/unit),
                   cfg["outcome_in_game_target"]*rows[:,2] + (1-cfg["outcome_in_game_target"])*rows[:,1]]
    reference = np.r_[shallow, game_ref]
    weights = np.r_[np.full(len(pmeta), cfg["public_pair_weight"]),
                    np.full(probed.sum(), cfg["selfplay_pair_weight"]),
                    np.full(len(rows), cfg["selfplay_game_position_weight"])]
    training = np.r_[ptrain, rows[:,0].astype(bool)][ids]
    native_factor = (935 + meta[:,4]*93//5116)/1024*(218-np.minimum(meta[:,5],120))/176/16
    buckets = meta[:,0]
    all_features = np.empty((len(meta),32), dtype=np.int32)
    native_change = np.zeros(len(meta))
    profile = {"version":1, "pairs":list(range(384)), "threats":True, "output":[]}
    stack_training_mass = []
    for b in range(16):
        local = buckets == b
        old = model.tails[b]
        all_features[local] = latent(fc1[local], old)
        train_terms = training & (buckets[ids] == b)
        w = weights[train_terms]
        native_bias, *native_weights = struct.unpack("<i32b", old[-36:].tobytes())
        native_weights = np.array(native_weights)
        fitted_weights = native_weights.copy()
        fitted_bias = native_bias
        if w.sum() >= cfg["minimum_effective_stack_mass"]:
            take = ids[train_terms]
            slope, offset, center = train_stack(all_features[take], native_factor[take], w,
                                                reference[train_terms], target[train_terms], cfg)
            fitted_weights = np.clip(native_weights + np.rint(cfg["shrink"]*slope).astype(int), -128, 127)
            fitted_bias += round(cfg["shrink"]*offset - center @ (fitted_weights-native_weights))
        profile["output"].append({"weight":fitted_weights.tolist(), "bias":fitted_bias})
        stack_training_mass.append(float(w.sum()))
        original_cp, _ = forward(fc1[local], old, meta[local])
        if not np.array_equal(original_cp, meta[local,1]):
            raise ValueError("Python and native parent head disagree")
        updated = old.copy()
        updated[-36:] = np.frombuffer(struct.pack("<i32b", fitted_bias, *fitted_weights), dtype="u1")
        new_cp, _ = forward(fc1[local], updated, meta[local])
        native_change[local] = new_cp - original_cp
    args.out.mkdir(exist_ok=True, parents=True)
    profile_path = args.out / "head.json"
    raw = patch_output(args.base.read_bytes(), profile)
    profile["network_sha256"] = hashlib.sha256(raw).hexdigest()
    save(profile_path, profile)
    if materialize(args.base, profile_path) != raw:
        raise ValueError("standalone restorer disagrees with training export")
    args.net_out.parent.mkdir(exist_ok=True, parents=True)
    args.net_out.write_bytes(raw)
    probe_check = extract(args.extractor, args.net_out, fens)["meta"][:,1]
    if not np.array_equal(probe_check, meta[len(pmeta):,1] + native_change[len(pmeta):]):
        raise ValueError("quantized candidate evaluation mismatch")

    evaluation = {}
    subsets = (("public_depth", np.arange(len(pmeta)), expit(scores[:,1]/unit)),
               ("selfplay_depth", np.arange(len(pmeta), len(deep)), expit(deep[len(pmeta):]/unit)),
               ("selfplay_result", np.arange(len(deep), len(ids)), rows[:,2]))
    for name, subset, y in subsets:
        for split, allowed in (("train", training), ("validation", ~training)):
            mask = allowed[subset]
            j = subset[mask]
            expected = y[mask]
            before = reference[j]/unit
            shift = native_change[ids[j]]/unit
            evaluation[f"{name}_{split}"] = {
                "positions": len(j),
                "mean_abs_change_cp": float(np.mean(np.abs(shift*unit))),
                "base_ce": float(np.mean(np.logaddexp(0,before)-expected*before)),
                "model_ce": float(np.mean(np.logaddexp(0,before+shift)-expected*(before+shift)))}
    report = {"network_sha256":profile["network_sha256"], "plan_sha256":digest(OUT/"plan.json"),
              "extractor_sha256":digest(args.extractor), "source_files":sources,
              "selfplay_deals":len(deals), "selfplay_shards":shards,
              "selfplay_index_sha256":{p.parent.name:digest(p) for p in sorted(r2.glob("shards/shard-*/games.json"))},
              "native_verified_selfplay_positions":len(fens), "stack_training_mass":stack_training_mass,
              "metrics":evaluation}
    save(args.out/"metrics.json", report)
    print(json.dumps({"network":profile["network_sha256"], "metrics":evaluation}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "extractor", "public-activations", "out", "net-out"):
        parser.add_argument("--"+key, type=Path, required=True)
    run(parser.parse_args())
