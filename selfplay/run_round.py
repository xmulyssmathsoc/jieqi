"""Run a self-play, training, and colour-paired development cycle on the local CPU."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from selfplay.generate import digest
from selfplay.network import materialize


def logged(cmd, location, env):
    with location.open("a") as stream:
        stream.write(json.dumps([str(x) for x in cmd]) + "\n")
        stream.flush()
        child = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env)
    if child.returncode:
        raise RuntimeError(f"command failed ({child.returncode}); see {location}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent", "baseline-net", "engine", "extractor", "net-out"):
        p.add_argument("--"+name, required=True,type=Path)
    p.add_argument("--campaign",required=True)
    p.add_argument("--seed",required=True,type=int,help="development evaluation seed")
    p.add_argument("--shards",type=int,default=16)
    p.add_argument("--games-per-shard",type=int,default=32)
    p.add_argument("--nodes",type=int,default=8192)
    p.add_argument("--pairs",type=int,default=32)
    a=p.parse_args()
    r=a.out
    r.mkdir(exist_ok=True,parents=True)
    config={"campaign":a.campaign,"seed":a.seed,"shards":a.shards,"games_per_shard":a.games_per_shard,
            "nodes":a.nodes,"pairs":a.pairs,"movetime":50,"parent":digest(a.parent),"engine":digest(a.engine),
            "baseline_net":digest(a.baseline_net),"extractor":digest(a.extractor)}
    manifest=r/"round.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("round configuration changed; start a new output directory")
    manifest.write_text(json.dumps(config,indent=2)+"\n")
    env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
    py=sys.executable
    logged([py,"-m","selfplay.generate","--engine",a.engine,"--net",a.parent,"--campaign",a.campaign,
            "--nodes",str(a.nodes),"--games-per-shard",str(a.games_per_shard),"--shards",str(a.shards),
            "--out",r/"shards"],r/"generator-invocation.log",env)
    expected = {f"shard-{i:04d}" for i in range(a.shards)}
    if {s.name for s in (r/"shards").glob("shard-*")} != expected:
        raise ValueError("shard set differs from the frozen round configuration")
    from selfplay.audit import audit
    (r/"training-data-audit.json").write_text(json.dumps(audit(r/"shards"),indent=2)+"\n")
    model=r/"model"
    if (model/"metrics.json").exists():
        metrics=json.loads((model/"metrics.json").read_text())
        if (metrics["parent"]!=digest(a.parent) or metrics["extractor"]!=digest(a.extractor)
                or len(metrics["datasets"])!=a.shards or any(digest(Path(s["shard"])/"observations.bin.gz")!=s["sha256"]
                for s in metrics["datasets"])):
            raise ValueError("stored model data or extractor mismatch")
        weights=json.loads((model/"head.json").read_text())
        if materialize(a.parent,weights,a.net_out)!=metrics["model"]:
            raise ValueError("stored model checksum mismatch")
    else:
        logged([py,"-m","selfplay.train","--parent",a.parent,"--extractor",a.extractor,"--shards",r/"shards",
                "--out",model,"--net-out",a.net_out],r/"training.log",env)
    d=r/"development"
    d.mkdir(exist_ok=True)
    logged([py,"arena/match.py","--candidate",a.engine,"--candidate-option",f"EvalFile={a.net_out.resolve()}",
            "--baseline",a.engine,"--baseline-option",f"EvalFile={a.baseline_net.resolve()}","--movetime","50",
            "--hash","16","--pairs",str(a.pairs),"--seed",str(a.seed),"--jobs","1","--out",d],d/"run.log",env)
    logged([py,"arena/audit.py",d],d/"audit.log",env)
    ans=subprocess.run([py,"research/summarize.py",d],text=True,stdout=subprocess.PIPE,check=True)
    (d/"analysis.json").write_text(ans.stdout)
    print(ans.stdout,flush=True)


if __name__=="__main__":
    main()
