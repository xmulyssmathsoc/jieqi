"""Alternate fixed-depth official and candidate searches. Record timing and correctness."""
import argparse
import json
from pathlib import Path
import re
import statistics
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("official", type=Path)
parser.add_argument("candidate", type=Path)
parser.add_argument("--samples", type=int, default=7)
parser.add_argument("--depth", type=int, default=13)
args = parser.parse_args()
values = {"official": [], "candidate": []}
records = []
for i in range(args.samples):
    for name in (("official", "candidate") if i % 2 == 0 else ("candidate", "official")):
        exe = getattr(args, name).resolve()
        raw = subprocess.check_output([exe, "bench", str(args.depth)], cwd=exe.parent, text=True)
        nodes = int(re.search(r"Nodes searched:\s*(\d+)", raw)[1])
        nps = int(re.search(r"Nodes/second\s*:\s*(\d+)", raw)[1])
        moves = [line for line in raw.splitlines() if line.startswith("bench ")]
        if records and moves != records[0]["decisions"]:
            raise RuntimeError("search results differ in the fixed-depth benchmark")
        values[name].append(nps)
        records.append(dict(sample=i, name=name, nps=nps, nodes=nodes, decisions=moves))
medians = {k: statistics.median(v) for k, v in values.items()}
print(json.dumps(dict(depth=args.depth, medians=medians, ratio=medians["candidate"]/medians["official"],
                      records=records), indent=2))
