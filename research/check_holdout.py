"""Verify a frozen match and compare its deal IDs with the archived data."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text())


def planned_deals(seed, count):
    return {str(int.from_bytes(hashlib.sha256(
        f"jieqi-pair-v1/{seed}/{pair}".encode()).digest()[:8], "little")) for pair in range(count)}


def collect_ids(path, field):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        return {str(json.loads(line)[field]) for line in stream if line.endswith(b"\n")}


def check(directory, verify_runtime=False):
    directory = directory.resolve()
    freeze = read_json(directory / "freeze.json")
    actual = read_json(directory / "manifest.json")
    for key in ("seed", "pairs", "go", "threads", "hash_mb", "jobs", "ponder", "runner_sha256", "referee_sha256"):
        if freeze[key] != actual[key]:
            raise ValueError(f"Protocol mismatch for {key}")
    physical_files = {ROOT / name: value for name, value in freeze.get("dependencies", {}).items()}
    for side in ("candidate", "baseline"):
        if freeze[side] != actual[side]["sha256"]:
            raise ValueError(f"{side} components differ from freeze")
        spec = actual[side]
        for key, expected in freeze[side].items():
            path = Path(spec["path"] if key == "engine" else spec["options"][key])
            if path.is_relative_to("/workspace/jieqi"):
                path = ROOT / path.relative_to("/workspace/jieqi")
            physical_files[path] = expected
    if verify_runtime:
        for path, expected in physical_files.items():
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Runtime file differs from the frozen copy: {path}")
    planned = planned_deals(actual["seed"], actual["pairs"])
    checked = {"other_arena_logs": set(), "published_training_games": set(),
               "additional_published_training_games": set(), "native_selfplay_deal_ids": set()}
    files = subprocess.check_output(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=ROOT)
    for name in sorted(set(files.decode().split("\0")) - {""}):
        path = ROOT / name
        if path.parent == directory or not path.is_file():
            continue
        if path.name == "games.jsonl" and (path.parent / "manifest.json").is_file():
            checked["other_arena_logs"].update(collect_ids(path, "seed"))
        elif name.startswith("research/data/jqe-formal/") and path.name == "games.jsonl.gz":
            checked["published_training_games"].update(collect_ids(path, "seed"))
        elif name.startswith("research/external-data/jqe-202610/") and path.name == "games.jsonl.gz":
            checked["additional_published_training_games"].update(collect_ids(path, "seed"))
        elif name.startswith("selfplay/") and path.name == "games.json" and path.parent.name.startswith("shard-"):
            checked["native_selfplay_deal_ids"].update(str(g["deal"]) for g in read_json(path)["games"])
    comparison = {name: {"unique_ids": len(ids), "common_ids": sorted(ids & planned)} for name, ids in checked.items()}
    if any(item["common_ids"] for item in comparison.values()):
        raise ValueError(f"Overlapping deal IDs: {comparison}")
    return {"frozen_components_match": True, "runtime_files_rehashed": len(physical_files) if verify_runtime else None,
            "distinct_planned_deals": len(planned), "id_overlap_check": comparison}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--runtime", action="store_true", help="Also rehash the installed executable, weights and declared dependencies")
    args = parser.parse_args()
    print(json.dumps(check(args.directory, args.runtime), indent=2))
