"""Resume fixed-length, independently seeded shards of official-engine self-play."""
import argparse
import fcntl
import gzip
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path
from selfplay.records import games, native_deal_seed, ROW


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_shard(cfg, index, out, engine, net):
    folder = out / f"shard-{index:04d}"
    if folder.is_dir():
        meta = json.loads((folder / "games.json").read_text())
        if meta["shard"] != index or digest(folder / "observations.bin.gz") != meta["compressed_sha256"]:
            raise ValueError("saved shard failed integrity check")
        return
    encoded = f"jieqi-selfplay-v1/{cfg['campaign']}/{index}".encode()
    seed = int.from_bytes(hashlib.sha256(encoded).digest()[:8], "little")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        rawfile = stage / "observations.bin"
        cmd = [str(engine), "selfplay", "games", str(cfg["games_per_shard"]), "nodes", str(cfg["nodes"]),
               "random", "0", "threads", "1", "hash", "8", "seed", str(seed),
               "maxply", "1000", "evalfile", str(net), "out", str(rawfile)]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, timeout=3600, check=True)
        if (f"selfplay done {cfg['games_per_shard']} games" not in proc.stdout
                or f"selfplay: loaded {net}" not in proc.stdout
                or "apply failed" in proc.stdout):
            raise ValueError(proc.stdout)
        data = rawfile.read_bytes()
        records, red_results = [], []
        offset = 0
        for j, game in enumerate(games(data)):
            key = native_deal_seed(seed, j)
            result = game[0][15]
            partition = "validation" if hashlib.sha256(f"fold-v1/{key}".encode()).digest()[0] < 51 else "train"
            records.append({"deal": str(key), "index": j, "offset_records": offset, "plies": len(game),
                            "red_result": result, "partition": partition})
            offset += len(game)
            red_results.append(result)
        n = cfg["games_per_shard"]
        counts = (red_results.count(1), red_results.count(-1), red_results.count(0))
        if (len(records) != n or offset * ROW.size != len(data)
                or f"games {n} red {counts[0]} black {counts[1]} draw {counts[2]} records {offset}" not in proc.stdout):
            raise ValueError("game record totals disagree with native self-play report")
        (stage / "generator.log").write_text(proc.stdout.replace(str(stage), "$STAGE"))
        gz = stage / "observations.bin.gz"
        gz.write_bytes(gzip.compress(data, compresslevel=9, mtime=0))
        (stage / "games.json").write_text(json.dumps({
            "shard": index, "seed": str(seed), "red_wins_black_wins_draws": counts, "records": offset,
            "raw_sha256": digest(rawfile), "compressed_sha256": digest(gz), "games": records
        }, indent=2) + "\n")
        rawfile.unlink()
        stage.rename(folder)
        print(f"completed {folder.name}: {len(records)} games, {offset} plies", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", type=Path, required=True)
    ap.add_argument("--net", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--nodes", type=int, default=8192)
    ap.add_argument("--games-per-shard", type=int, default=32)
    ap.add_argument("--shards", type=int, default=16)
    a = ap.parse_args()
    if min(a.nodes, a.games_per_shard, a.shards) < 1:
        ap.error("positive search and sample sizes required")
    out = a.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    cfg = {"campaign": a.campaign, "nodes": a.nodes, "threads": 1, "hash_mb": 8,
           "random_plies": 0, "max_plies": 1000, "games_per_shard": a.games_per_shard,
           "format": "AB TrainRecord 112 LE", "engine_sha256": digest(a.engine), "net_sha256": digest(a.net)}
    # Lock the directory descriptor without adding a transient tracked file.
    import os
    fd = os.open(out, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        manifest = out / "config.json"
        if manifest.exists() and json.loads(manifest.read_text()) != cfg:
            raise ValueError("existing campaign configuration differs")
        manifest.write_text(json.dumps(cfg, indent=2) + "\n")
        for index in range(a.shards):
            make_shard(cfg, index, out, a.engine.resolve(), a.net.resolve())
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
