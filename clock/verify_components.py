"""Verify all predeclared local bytes and compare them to the actual engine manifest."""
import argparse
import hashlib
import json
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("protocol",type=Path)
p.add_argument("manifest",type=Path,nargs="?")
args=p.parse_args()
root=Path(__file__).resolve().parents[1]
cfg=json.loads(args.protocol.read_text())
pins=cfg["preregistered_sha256"]
for location,expected in pins.items():
    actual=hashlib.sha256((root/location).read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit("changed component: "+location)
if args.manifest is not None:
    actual=json.loads(args.manifest.read_text())
    for side in ("baseline","candidate"):
        shas=actual[side]["sha256"]
        if shas["engine"]!=pins[cfg[side]["path"]] or shas["EvalFile"]!=pins[cfg["nnue"]]:
            raise SystemExit("manifest mismatch: "+side)
    if actual["runner_sha256"]!=pins["clock/match.py"]:
        raise SystemExit("runner differs")
print(f"{len(pins)} frozen component digests verified")
