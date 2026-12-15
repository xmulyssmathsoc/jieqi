"""Verify the two frozen development arms and write the audit JSON to stdout."""
import hashlib
import json
import lzma
from math import fsum
import os
from pathlib import Path
import subprocess
import sys
import tempfile

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[1]
sys.path[:0] = [str(ROOT / "policy2"), str(ROOT / "research"), str(ROOT / "arena")]
from check_holdout import planned_deals
from study import contrast
from summarize import summarize
from timing import timing


def read_json(path):
    return json.loads(path.read_text())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def frozen_files(protocol):
    releases = {
        protocol["engines"]["v1"]: ROOT / "artifacts/maskfish-policy/engine.xz",
        protocol["engines"]["v2"]: ROOT / "policy2/release/engine.xz",
    }
    verified = {}
    for name, expected in protocol["sha256"].items():
        path = ROOT / name
        if name in releases and not path.is_file():
            data = lzma.decompress(releases[name].read_bytes())
        else:
            data = path.read_bytes()
        verified[name] = sha(data)
        require(verified[name] == expected, f"Frozen file differs: {name}")
    return verified


def check_manifest(arm, manifest, protocol):
    hashes = protocol["sha256"]
    settings = dict(seed=protocol["seed"], go=f"nodes {protocol['nodes']}", pairs=protocol["pairs"],
                    jobs=protocol["jobs"], threads=protocol["threads"], ponder=protocol["ponder"],
                    hash_mb=protocol["hash_mib"], runner_sha256=hashes["arena/match.py"],
                    referee_sha256=hashes["arena/build/libjieqi_rules.so"])
    for key, expected in settings.items():
        require(manifest[key] == expected, f"Manifest differs for {arm}/{key}")
    for side, variant in (("candidate", arm), ("baseline", "baseline")):
        spec = manifest[side]
        require(Path(spec["path"]).match(protocol["engines"][variant]), f"Wrong engine path for {side}")
        require(set(spec["options"]) == {"EvalFile"}, f"Unexpected {side} engine options")
        require(Path(spec["options"]["EvalFile"]).match(protocol["net"]), f"Wrong EvalFile path for {side}")
        require(spec["sha256"] == {"engine": hashes[protocol["engines"][variant]],
                                    "EvalFile": hashes[protocol["net"]]}, f"Wrong {side} fingerprints")


def audit_arm(arm, protocol, deals):
    directory = STUDY / arm
    manifest = read_json(directory / "manifest.json")
    check_manifest(arm, manifest, protocol)
    # Pin the library for this replay even when a caller has set a custom referee.
    env = dict(os.environ, JIEQI_NATIVE_LIBRARY=str(ROOT / "arena/build/libjieqi_rules.so"))
    replay = subprocess.check_output([sys.executable, ROOT / "arena/audit.py", directory],
                                     env=env, text=True).strip()
    paired = summarize(directory)
    require(paired == read_json(directory / "paired.json"), f"{arm} archived paired outcome differs")
    require(paired["complete"] and paired["technical"] == 0, f"{arm} incomplete or defective")
    games_file = directory / "games.jsonl"
    games = [json.loads(line) for line in games_file.read_text().splitlines()]
    require({g["seed"] for g in games} == deals, f"{arm} deals differ from freeze")
    stats = timing(directory)
    require(stats == read_json(directory / "timing.json"), f"{arm} archived times differ")
    totals = {}
    for side in ("candidate", "baseline"):
        moves = [event for g in games for ply, event in enumerate(g["moves"])
                 if g["black" if ply % 2 else "red"] == side]
        fields = {"ms": "response_ms", "time": "last_info_ms",
                  "nodes": "last_info_nodes", "depth": "last_info_depth"}
        measures = {}
        for field, label in fields.items():
            values = [event[field] for event in moves if field in event]
            measures[label] = {**stats[side].get(label, {}), "missing": len(moves) - len(values),
                               "sum": round(fsum(values), 2) if field == "ms" else sum(values)}
        totals[side] = dict(moves=len(moves), commanded_node_budget_sum=len(moves) * protocol["nodes"],
                            **measures)
    return dict(games_sha256=sha(games_file.read_bytes()), manifest_sha256=sha((directory / "manifest.json").read_bytes()),
                replay=replay, paired=paired, resources=totals)


def main():
    protocol = read_json(STUDY / "protocol.json")
    files = frozen_files(protocol)
    deals = planned_deals(protocol["seed"], protocol["pairs"])
    require(len(deals) == 32 and sorted(deals) == protocol["blinded_deal_ids"], "Invalid frozen deal list")
    require(protocol["arms"] == (["v1", "v2"] if protocol["seed"] % 2 == 0 else ["v2", "v1"]),
            "Registered arm order differs from seed parity")
    arms = {arm: audit_arm(arm, protocol, deals) for arm in protocol["arms"]}
    with tempfile.TemporaryDirectory() as tmp:
        differences = contrast(STUDY / "v1", STUDY / "v2", Path(tmp) / "contrast.json")
    require(differences == read_json(STUDY / "contrast.json"), "Archived paired contrast differs")
    passing = [arm for arm in arms if arms[arm]["paired"]["win_rate"] > 0.55]
    passing.sort(key=lambda arm: (-arms[arm]["paired"]["wins"], arm))
    result = dict(protocol_sha256=sha((STUDY / "protocol.json").read_bytes()),
                  verified_frozen_files=files, distinct_deals_per_arm=len(deals), arms=arms,
                  paired_v2_minus_v1={key: differences[key] for key in
                                       ("v2_minus_v1_wins", "v2_minus_v1_win_rate", "paired_95")},
                  passes_strict_win_rate_gate=passing, selected=passing[0] if passing else None,
                  counters="Each UCI counter is the last info before bestmove. Response times are measured by the referee.")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
