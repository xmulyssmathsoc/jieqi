"""Record two independent cold searches of one deterministic quiet position per deal."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import tempfile
from oracle.generate import Teacher
from selfplay.generate import digest
from selfplay.records import games
from selfplay.train import fen

BUDGETS = (4096, 131072)


def eligible(ply, row):
    return ply >= 3 and not row[16] & 3 and abs(row[14]) < 2400


def atomic_json(path, value):
    with tempfile.TemporaryDirectory(dir=path.parents[1]) as temp:
        stage = Path(temp) / path.name
        stage.write_text(json.dumps(value, separators=(",", ":")) + "\n")
        stage.replace(path)


def choose(game, deal):
    options = [ply for ply, row in enumerate(game) if eligible(ply, row)]
    if not options:
        return None
    salt = int.from_bytes(hashlib.sha256(f"probe-v1/{deal}".encode()).digest()[:8], "little")
    return options[salt % len(options)]


def search(teacher, pos, budget):
    teacher.send("ucinewgame")
    teacher.send("position fen " + pos)
    lines = teacher.ask(f"go nodes {budget}", "bestmove")
    report = next(s for s in reversed(lines) if s.startswith("info depth ") and " score " in s)
    score = re.search(r"score (cp|mate) (-?\d+)", report)
    if not score:
        raise ValueError(report)
    return {"budget":budget, "type":score[1], "score":int(score[2]), "move":lines[-1].split()[1], "info":report}


def probe(args):
    args.output.mkdir(exist_ok=True, parents=True)
    source_cfg = json.loads((args.shards / "config.json").read_text())
    if digest(args.net) != source_cfg["net_sha256"] or digest(args.engine) != source_cfg["engine_sha256"]:
        raise ValueError("probes must use the generating model and executable")
    worker = Teacher(args.engine.resolve(), args.net.resolve())
    try:
        for shard in sorted(args.shards.glob("shard-*")):
            data = (shard / "observations.bin.gz").read_bytes()
            meta = json.loads((shard / "games.json").read_text())
            shard_hash = hashlib.sha256(data).hexdigest()
            if shard_hash != meta["compressed_sha256"]:
                raise ValueError("training shard failed hashing")
            target = args.output / (shard.name + ".json")
            if target.exists():
                result = json.loads(target.read_text())
                if result["input_sha256"] != shard_hash or result["budgets"] != list(BUDGETS):
                    raise ValueError("saved probes do not match this shard and budget")
                continue
            rows = []
            for g, game in zip(meta["games"], games(gzip.decompress(data)), strict=True):
                ply = choose(game, g["deal"])
                if ply is None:
                    continue
                pos = fen(game[ply])
                labels = [search(worker, pos, n) for n in BUDGETS]
                rows.append({"deal":g["deal"], "partition":g["partition"], "ply":ply,
                             "fen":pos, "game_search_cp":game[ply][14], "labels":labels})
            atomic_json(target, {"input_sha256":shard_hash, "budgets":list(BUDGETS), "positions":rows})
            print(f"{shard.name}: {len(rows)} paired depth probes",flush=True)
    finally:
        worker.process.terminate()
        worker.process.wait()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("shards","engine","net","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    probe(parser.parse_args())
