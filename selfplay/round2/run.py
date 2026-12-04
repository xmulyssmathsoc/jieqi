"""Complete the frozen round-2 generation, depth probes, anchor ablation, and paired match."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from selfplay.audit import audit
from selfplay.generate import digest
from selfplay.network import materialize
from selfplay.reproduce import reproduce
from selfplay.run_round import logged
from selfplay.round2.probe import atomic_json


def run(args):
    out=Path(__file__).resolve().parent
    plan=json.loads((out/"plan.json").read_text())
    if digest(args.net)!=plan["parent_sha256"] or digest(args.engine)!=plan["baseline_engine_sha256"]:
        raise ValueError("round 2 requires the official executable and official network")
    env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
    py=sys.executable
    # Use distinct invocation and generation transcripts so an initially launched
    # generator can keep its stdout while this coordinator waits for the same lock.
    logged([py,"-m","selfplay.generate","--engine",args.engine,"--net",args.net,
            "--campaign",plan["campaign"],"--nodes",str(plan["nodes"]),
            "--games-per-shard",str(plan["games_per_shard"]),"--shards",str(plan["shards"]),
            "--out",out/"shards"],out/"coordinator.log",env)
    if len(list((out/"shards").glob("shard-*")))!=plan["shards"]:
        raise ValueError("wrong number of shards")
    atomic_json(out/"data-audit.json",audit(out/"shards"))
    if not (out/"reproducibility.json").exists():
        atomic_json(out/"reproducibility.json",reproduce(args.engine,args.net,out/"shards/shard-0000"))
    logged([py,"-m","selfplay.round2.probe","--shards",out/"shards","--engine",args.engine,
            "--net",args.net,"--output",out/"probes"],out/"probe.log",env)
    model=out/"model"
    if (model/"metrics.json").exists():
        metrics=json.loads((model/"metrics.json").read_text())
        if metrics["parent_sha256"]!=digest(args.net) or metrics["extractor_sha256"]!=digest(args.extractor):
            raise ValueError("source checkpoint mismatch")
        for src in metrics["datasets"]:
            if (digest(out/"shards"/src["shard"]/"observations.bin.gz")!=src["records"]
                    or digest(out/"probes"/(src["shard"]+".json"))!=src["labels"]):
                raise ValueError("training dataset mismatch")
        materialize(args.net,json.loads((model/plan["selected_model"]).read_text()),args.output_net)
    else:
        logged([py,"-m","selfplay.round2.fit","--shards",out/"shards","--probes",out/"probes",
                "--parent",args.net,"--extractor",args.extractor,"--out",model,"--net-out",args.output_net,
                "--control",out.parent/"round1/shards"],out/"training.log",env)
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        restored=materialize(args.net,json.loads((model/plan["selected_model"]).read_text()),Path(tmp)/"round2.nnue")
        if restored!=digest(args.output_net):
            raise ValueError("materialization mismatch")
        atomic_json(out/"restore-check.json",{"sha256":restored,"matches_playing_file":True})
    d=out/"development"
    d.mkdir(exist_ok=True)
    logged([py,"arena/match.py","--candidate",args.engine,"--candidate-option",f"EvalFile={args.output_net.resolve()}",
            "--baseline",args.engine,"--baseline-option",f"EvalFile={args.net.resolve()}",
            "--pairs",str(plan["development_pairs"]),"--seed",str(plan["development_seed"]),
            "--movetime",str(plan["development_movetime"]),"--hash",str(plan["development_hash_mb"]),
            "--jobs","1","--out",d],d/"run.log",env)
    logged([py,"arena/audit.py",d],d/"audit.log",env)
    summary=subprocess.run([py,"research/summarize.py",d],capture_output=True,text=True,check=True)
    (d/"analysis.json").write_text(summary.stdout)
    print(summary.stdout,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for f in ("engine","net","extractor","output-net"):
        p.add_argument("--"+f,type=Path,required=True)
    run(p.parse_args())
