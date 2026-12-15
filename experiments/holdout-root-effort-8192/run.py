"""Prepare, resume, or audit the frozen independent match. Run from any working directory."""
import argparse
import fcntl
import hashlib
import json
import lzma
from pathlib import Path
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from arena.match import engine_spec, LIB, Setup
from research.check_holdout import check, planned_deals

ENGINE = ROOT / ".cache/AB-JChess-20261127/abjchess-android-x86_64"
BASE = ENGINE.with_name("abjchess-20261127.nnue")
CANDIDATE = ROOT / ".cache/rootpolicy/effort/candidate/engine"
PACKAGE = ROOT / "rootpolicy/effort/release/engine.xz"


def report(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2)+"\n")
    os.replace(tmp, path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def execute(stage, args, filename, append=False):
    with (stage / filename).open("a" if append else "w") as log:
        subprocess.run([sys.executable, *args], cwd=ROOT, stdout=log,
                       stderr=subprocess.STDOUT, check=True)


def prepare(stage):
    freeze = json.loads((stage/"freeze.json").read_text())
    for name, expected in freeze["dependencies"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Frozen component changed: {name}")
    declaration = json.loads((stage/"seed.json").read_text())
    target = json.loads((stage/"layout-preflight.json").read_text())["targets"]["proposed"]
    seed, pairs = freeze["seed"], freeze["pairs"]
    ordered = [int.from_bytes(hashlib.sha256(f"jieqi-pair-v1/{seed}/{i}".encode()).digest()[:8],"little")
               for i in range(pairs)]
    commitment = hashlib.sha256("".join(Setup.from_seed(s).truth_string() for s in ordered).encode()).hexdigest()
    if not (seed == declaration["seed"] == target["master_seed"]
            and pairs == declaration["pairs"] == target["distinct_original_layouts"] == target["pairs"] == 100
            and commitment == target["ordered_layouts_sha256"] == freeze["ordered_layouts_sha256"]
            and hashlib.sha256(str(seed).encode()).hexdigest()==freeze["seed_decimal_sha256"] and not target["matches"]):
        raise ValueError("Pre-match layout commitment differs from the frozen schedule")
    data = lzma.decompress(PACKAGE.read_bytes())
    if hashlib.sha256(data).hexdigest() != freeze["candidate"]["engine"]:
        raise ValueError("Released candidate binary differs from freeze")
    if not CANDIDATE.exists():
        CANDIDATE.parent.mkdir(parents=True, exist_ok=True)
        tmp = CANDIDATE.with_suffix(".stage")
        tmp.write_bytes(data)
        tmp.chmod(0o755)
        os.replace(tmp, CANDIDATE)
    manifest = {name: engine_spec(exe, [f"EvalFile={BASE}"])
                for name, exe in (("baseline", ENGINE), ("candidate", CANDIDATE))}
    for name in ("baseline", "candidate"):
        if manifest[name]["sha256"] != freeze[name]:
            raise ValueError(f"Unexpected {name} binary or weights")
    manifest.update({key:freeze[key] for key in ("go","hash_mb","threads","ponder","jobs","pairs","seed")})
    manifest.update(referee_sha256=digest(LIB), runner_sha256=digest(ROOT/"arena/match.py"))
    path = stage/"manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Proposed runtime differs from the original manifest")
    if not path.exists():
        report(path, manifest)
    expected_deals = planned_deals(freeze["seed"], freeze["pairs"])
    if len(expected_deals) != freeze["pairs"]:
        raise ValueError("Duplicate planned layout")
    # Include prior registered schedules even when they have not finished.
    for prev in ROOT.rglob("manifest.json"):
        if prev.parent == stage or ".cache" in prev.parts:
            continue
        cfg = json.loads(prev.read_text())
        if (isinstance(cfg, dict) and all(k in cfg for k in ("pairs","candidate","baseline","seed"))
                and expected_deals & planned_deals(cfg["seed"],cfg["pairs"])):
            raise ValueError(f"Deal collision with {prev}")
    independent = check(stage, verify_runtime=True)
    if not (stage/"freeze-audit.json").exists():
        report(stage/"freeze-audit.json", independent)
    return freeze


def recover_tail(stage):
    path = stage/"games.jsonl"
    if path.exists():
        content = path.read_bytes()
        if content and not content.endswith(b"\n"):
            start = content.rfind(b"\n") + 1
            tail = content[start:]
            try:
                json.loads(tail)
            except ValueError:
                # Preserve the incomplete write for inspection, and finish that slot again.
                evidence = stage/("interrupted-tail-" + hashlib.sha256(tail).hexdigest()[:16] + ".bin")
                evidence.write_bytes(tail)
                with path.open("rb+") as dest:
                    dest.truncate(start)
            else:
                with path.open("ab") as dest:
                    dest.write(b"\n")


def run(args):
    stage = args.stage.resolve()
    fd = os.open(stage, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = prepare(stage)
        if args.prepare:
            return
        if not args.audit_only:
            recover_tail(stage)
            execute(stage, ["arena/match.py", "--candidate", CANDIDATE, "--candidate-option", f"EvalFile={BASE}",
                            "--baseline", ENGINE, "--baseline-option", f"EvalFile={BASE}",
                            "--nodes", str(cfg["go"].split()[1]), "--hash", str(cfg["hash_mb"]),
                            "--pairs", str(cfg["pairs"]), "--jobs", str(cfg["jobs"]), "--seed", str(cfg["seed"]),
                            "--out", stage], "console.log", append=True)
        execute(stage, ["arena/audit.py", stage], "audit.log")
        execute(stage, ["research/summarize.py", stage], "paired.json")
        execute(stage, ["arena/timing.py", stage], "timing.json")
        execute(stage, ["research/check_layouts.py", "--match", stage], "layout-final.json")
        current = json.loads((stage/"layout-final.json").read_text())["targets"][str(stage.relative_to(ROOT))]
        if current["ordered_layouts_sha256"] != cfg["ordered_layouts_sha256"] or current["matches"]:
            raise ValueError("Played layouts differ from the pre-match commitment or overlap prior data")
        report(stage/"runtime-audit.json", check(stage, verify_runtime=True))
        result = json.loads((stage/"paired.json").read_text())
        if not result["complete"] or result["technical"] or result["played"] != 200:
            raise ValueError("Incomplete valid match")
        print(json.dumps(result, indent=2), flush=True)
    finally:
        os.close(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=HERE)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true", help="Check manifests, prior layouts and weights without playing")
    modes.add_argument("--audit-only", action="store_true", help="Verify an already-completed match")
    run(parser.parse_args())
