"""Log aggregate CPU scheduling conditions during a clock match; no process details."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import time

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("folder",type=Path)
args=parser.parse_args()
cgroup=Path("/sys/fs/cgroup")
with (args.folder/"host-samples.jsonl").open("a") as out:
    while not (args.folder/"summary.json").exists():
        fields=(cgroup/"cpu.stat").read_text().splitlines()
        counts={k:int(n) for k,n in (s.split() for s in fields)}
        data={"utc":dt.datetime.now(dt.timezone.utc).isoformat(),"cpu_max":(cgroup/"cpu.max").read_text().strip(),
              "affinity_count":len(os.sched_getaffinity(0)),
              "cgroup_usage_us":counts["usage_usec"],"cgroup_throttled_us":counts["throttled_usec"],
              "cgroup_periods":counts["nr_periods"],"cgroup_throttled_periods":counts["nr_throttled"]}
        out.write(json.dumps(data,separators=(",",":"))+"\n");out.flush()
        time.sleep(30)
