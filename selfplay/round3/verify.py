"""Reconstruct round-three supervision splits, compare the native model, and replay development."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from model.distill.dataset import positions
from model.distill.restore import materialize
from selfplay.audit import audit
from selfplay.records import games
from selfplay.round2.probe import choose
from selfplay.train import fen


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def labels(path):
    with path.open() as src:
        rows = [json.loads(line) for line in src]
    result = {r["i"]: r for r in rows}
    require(len(result) == len(rows), f"duplicate search index in {path}")
    return result


def public_data(archive, metrics, plan, folds, validation_rows):
    corpus = ROOT / "research/data/jqe-formal"
    source_hashes = {}
    all_seeds, index_seeds = set(), []
    for path in sorted(corpus.glob("*/games.jsonl.gz")):
        source_hashes[path.parent.name] = digest(path)
        with gzip.open(path, "rt") as src:
            for line in src:
                game = json.loads(line)
                seed = int(game["seed"])
                all_seeds.add(seed)
                index_seeds.extend(seed for ply in range(4, len(game["moves"])) if (game["pair"] + ply) % 3 == 0)
    for name, expected in metrics["source_files"].items():
        require(digest(archive if name == "full.npz" else ROOT / name) == expected, f"wrong input hash: {name}")
    with np.load(archive) as data:
        training = data["train"]
    shallow_path = ROOT / "model/distill/labels/teacher.jsonl"
    deep_path = ROOT / "model/distill/deep-labels/teacher.jsonl"
    shallow, deep = labels(shallow_path), labels(deep_path)
    for path, budget in ((shallow_path, plan["public_shallow_nodes"]), (deep_path, plan["public_deep_nodes"])):
        manifest = read(path.parent / "manifest.json")
        require(manifest["nodes"] == budget and manifest["net_sha256"] == plan["parent_sha256"], "wrong teacher")
    counts = Counter()
    with gzip.open(ROOT/"research/data/teacher-inputs.fen.gz", "rt") as src:
        for i, (seed, train, pos, line) in enumerate(zip(index_seeds, training, positions(corpus), src, strict=True)):
            public_fen, generated_train, _ = pos
            require(train == generated_train == (seed % 5 != 0) and public_fen == line.rstrip(), f"public row {i}")
            if i in shallow:
                require(shallow[i]["fen"] == public_fen, f"shallow FEN {i}")
            if i in deep:
                a, b = shallow[i], deep[i]
                require(b["fen"] == public_fen, f"deep FEN {i}")
                if a["type"] == b["type"] == "cp" and max(abs(a["score"]), abs(b["score"])) < 2500:
                    split = "train" if train else "validation"
                    counts[f"public_depth_{split}"] += 1
                    folds[split].add(public_fen)
                    if not train:
                        validation_rows["public_depth"][public_fen] += 1
    require(set(deep) <= set(shallow) and all(0 <= i < len(training) for i in shallow), "unmatched label")
    return all_seeds, counts, {"game_archives":source_hashes, "unique_deals":len(all_seeds),
                               "replayed_positions":len(training), "shallow_labels":len(shallow), "deep_labels":len(deep)}


def native_data(metrics, plan, folds, validation_rows):
    campaign_seeds, counts, reports = {}, Counter(), {}
    source_checks = {row["shard"]: row for row in metrics["selfplay_shards"]}
    for campaign in ("round1", "round2"):
        folder = ROOT / "selfplay" / campaign
        reports[campaign] = audit(folder / "shards")
        if campaign == "round2":
            config = read(folder/"shards/config.json")
            require(config["nodes"] == plan["selfplay_game_nodes"] and config["net_sha256"] == plan["parent_sha256"],
                    "selfplay training configuration")
        seeds = set()
        for path in sorted(folder.glob("shards/shard-*/games.json")):
            indices = read(path)["games"]
            seeds.update(int(i["deal"]) for i in indices)
            if campaign == "round1":
                continue
            name = path.parent.name
            records = path.parent / "observations.bin.gz"
            probe_path = folder / "probes" / (name + ".json")
            ref = source_checks[name]
            require(digest(path) == metrics["selfplay_index_sha256"][name] and digest(records) == ref["records"]
                    and digest(probe_path) == ref["labels"], f"selfplay source mismatch {name}")
            probe_file = read(probe_path)
            budgets = [plan["selfplay_shallow_nodes"], plan["selfplay_deep_nodes"]]
            require(probe_file["budgets"] == budgets and probe_file["input_sha256"] == ref["records"], "probe header")
            probes = {int(p["deal"]):p for p in probe_file["positions"]}
            require(len(probes) == len(probe_file["positions"]), "duplicate probe")
            for idx, game in zip(indices, games(gzip.decompress(records.read_bytes())), strict=True):
                split = idx["partition"]
                selected = choose(game, idx["deal"])
                for ply, row in enumerate(game):
                    if ply < 3 or row[16] & 3 or abs(row[14]) >= 2400:
                        continue
                    counts[f"selfplay_result_{split}"] += 1
                    observation = fen(row)
                    folds[split].add(observation)
                    if split == "validation":
                        validation_rows["selfplay_result"][observation] += 1
                    if ply == selected:
                        probe = probes.pop(int(idx["deal"]))
                        require((probe["ply"], probe["partition"], probe["fen"], probe["game_search_cp"])
                                == (ply, split, observation, row[14]), "probe position")
                        a, b = probe["labels"]
                        require([a["budget"],b["budget"]] == budgets, "probe label budget")
                        if a["type"] == b["type"] == "cp" and max(abs(a["score"]), abs(b["score"])) < 2500:
                            counts[f"selfplay_depth_{split}"] += 1
                            if split == "validation":
                                validation_rows["selfplay_depth"][observation] += 1
            require(not probes, "unused probes")
        campaign_seeds[campaign] = seeds
    require(not campaign_seeds["round1"] & campaign_seeds["round2"], "repeated selfplay deal")
    return set.union(*campaign_seeds.values()), counts, reports


def main(args):
    dev = HERE / "development"
    plan, freeze, metrics = read(HERE/"plan.json"), read(dev/"freeze.json"), read(HERE/"model/metrics.json")
    match = read(dev/"manifest.json")
    require(digest(HERE/"fit.py") == freeze["fit_sha256"] and digest(HERE/"plan.json") ==
            freeze["plan_sha256"] == metrics["plan_sha256"], "frozen input changed")
    require(digest(args.base) == plan["parent_sha256"] == match["baseline"]["sha256"]["EvalFile"], "parent changed")
    require(match["seed"] == plan["development_seed"] and match["pairs"] == plan["development_pairs"]
            and match["go"] == f'nodes {plan["development_nodes"]}' and match["threads"] == plan["development_threads"]
            and match["hash_mb"] == plan["development_hash_mb"] and match["jobs"] == plan["development_jobs"]
            and match["candidate"]["sha256"]["engine"] == match["baseline"]["sha256"]["engine"] and not match["ponder"],
            "match conditions changed")
    native = materialize(args.base, HERE/"model/head.json")
    native_hash = hashlib.sha256(native).hexdigest()
    require(native_hash == metrics["network_sha256"] == freeze["candidate_sha256"] ==
            match["candidate"]["sha256"]["EvalFile"] == read(HERE/"model/head.json")["network_sha256"], "model changed")
    folds = {"train":set(), "validation":set()}
    validation_rows = {task:Counter() for task in ("public_depth", "selfplay_depth", "selfplay_result")}
    public_seeds, p_counts, public = public_data(args.activations, metrics, plan, folds, validation_rows)
    native_seeds, n_counts, campaigns = native_data(metrics, plan, folds, validation_rows)
    counts = p_counts + n_counts
    require(dict(counts) == {k:v["positions"] for k,v in metrics["metrics"].items()}, "fitting split counts")
    require(not native_seeds & public_seeds, "deal collision between input sources")
    replay = subprocess.check_output([sys.executable, ROOT/"arena/audit.py", dev], text=True).strip()
    rows = [json.loads(line) for line in (dev/"games.jsonl").read_text().splitlines()]
    new_seeds = {int(r["seed"]) for r in rows}
    require(not new_seeds & (public_seeds | native_seeds), "development seed collision")
    for other in ROOT.rglob("games.jsonl"):
        if other.parent == dev or any(part.startswith(".") for part in other.relative_to(ROOT).parts):
            continue
        other_manifest = other.with_name("manifest.json")
        if not other_manifest.is_file() or "pairs" not in read(other_manifest):
            continue
        with other.open() as src:
            require(all(int(json.loads(line)["seed"]) not in new_seeds for line in src), f"reused deal in {other}")
    return {"native_sha256":native_hash, "weights_file_sha256":digest(HERE/"model/head.json"),
            "public_corpus":public, "native_replay":campaigns, "verified_supervision_terms":dict(sorted(counts.items())),
            "train_validation_shared_distinct_complete_FENs":len(folds["train"] & folds["validation"]),
            "validation_terms_with_complete_FEN_seen_in_training":{
                task:sum(n for position,n in terms.items() if position in folds["train"])
                for task,terms in validation_rows.items()},
            "public_native_seed_overlap":0, "development_seed_overlap_with_training_validation_or_other_matches":0,
            "development_deals":len(new_seeds), "development_plies_replayed":sum(r["plies"] for r in rows),
            "development_replay":replay, "match_games_sha256":digest(dev/"games.jsonl")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT/".cache/AB-JChess-20261127/abjchess-20261127.nnue")
    parser.add_argument("--activations", type=Path, default=ROOT/".cache/distill-work/full.npz")
    print(json.dumps(main(parser.parse_args()), indent=2, ensure_ascii=False))
