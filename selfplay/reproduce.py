"""Replay a shard's first training game byte-for-byte with the pinned binary."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from selfplay.generate import digest
from selfplay.records import ROW


def reproduce(engine, net, shard):
    cfg=json.loads((shard.parent / "config.json").read_text())
    meta=json.loads((shard / "games.json").read_text())
    if digest(engine)!=cfg["engine_sha256"] or digest(net)!=cfg["net_sha256"]:
        raise ValueError("wrong generation executable or network")
    n=meta["games"][0]["plies"]
    expected=gzip.decompress((shard/"observations.bin.gz").read_bytes())[:n*ROW.size]
    with tempfile.TemporaryDirectory() as work:
        output=Path(work)/"native.bin"
        run=subprocess.run([engine.resolve(),"selfplay","games","1","nodes",str(cfg["nodes"]),
                            "random","0","threads","1","hash",str(cfg["hash_mb"]),"seed",meta["seed"],
                            "maxply",str(cfg["max_plies"]),"evalfile",net.resolve(),"out",output],
                           stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,check=True)
        actual=output.read_bytes()
    result={"shard":meta["shard"],"game_index":0,"records":n,"byte_identical":expected==actual,
            "expected":hashlib.sha256(expected).hexdigest(),"actual":hashlib.sha256(actual).hexdigest(),
            "native_log":run.stdout.replace(work,"$STAGE").splitlines()}
    if not result["byte_identical"]:
        raise ValueError(result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("engine","net","shard"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    print(json.dumps(reproduce(a.engine,a.net,a.shard),indent=2))
