"""Distill move-only transposition hints from independent observer-history searches."""
from array import array
from collections import Counter
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"arena")]
from book.policy import reflect
from match import Engine, engine_spec, sha

DIR = ROOT/"warmstart"
CACHE = ROOT/".cache/warmstart"
EXE = CACHE/"bin/abjchess-x86-64-avx512icl"
NET = ROOT/".cache/AB-JChess-20261127/abjchess-20261127.nnue"
SIZE = 1 << 20
RECORD = struct.Struct("<QHB")


def positions():
    counts = Counter()
    fingerprints = {}
    for file in sorted((ROOT/"bandit/train").glob("*.jsonl.gz")):
        fingerprints[file.name] = sha(file)
        with gzip.open(file, "rt") as f:
            for line in f:
                history = [[], []]
                for ply, tok in enumerate(json.loads(line)["moves"][:8]):
                    actor = ply % 2
                    for prefix in (history[actor], list(map(reflect, history[actor]))):
                        counts[" ".join(prefix)] += 1
                    public, _, private = tok.partition("/")
                    history[actor].append(public + private)
                    history[1-actor].append(public)
    # Weight natural tournament openings heavily; also include less-frequent second- and third-ply decisions.
    chosen = set()
    for ply, limit in enumerate((1, 35, 120, 90, 70, 48, 35, 20)):
        by_ply = [k for k in counts if len(k.split()) == ply]
        chosen.update(sorted(by_ply, key=lambda k:(-counts[k],k))[:limit])
    return sorted(chosen, key=lambda k:(-counts[k], k)), counts, fingerprints


def train():
    if "JIEQI_TT_SEED" in os.environ:
        raise ValueError("teacher must start cold")
    prefixes, counts, input_shas = positions()
    config = dict(teacher=sha(EXE), net=sha(NET), patch=sha(DIR/"priors.patch"), generator=sha(__file__),
                  source="26ed809bed760f112455f17126983ed5bf1e51bc", profile="AB original source, 1 thread, hash=16 MiB",
                  input_files=input_shas, slots=SIZE, records="little endian uint64 full key, uint16 move, uint8 training depth")
    (DIR/"training-manifest.json").write_text(json.dumps(config, indent=2)+"\n")
    table = bytearray(SIZE * RECORD.size)
    rank = array("I", [0]) * SIZE
    engine = Engine(engine_spec(EXE,["EvalFile="+str(NET)]), 16)
    dump = CACHE/"last-dump.bin"
    exported = 0
    try:
        with (DIR/"searches.jsonl").open("w") as log:
            for index, state in enumerate(prefixes):
                n = counts[state]
                # Cap rare positions at an economical budget, search common roots and reveals deeper.
                budget = min(2_000_000, 140_000 + 3_500*n)
                engine.send("ucinewgame")
                engine.send("isready")
                engine.wait("readyok", 30)
                m, details = engine.search(state.split(), f"nodes {budget}")
                engine.send("ttdump " + str(dump))
                line, _ = engine.wait("ttdump", 30)
                data = dump.read_bytes()
                expected = int(line.split()[1])
                if len(data) != expected * RECORD.size:
                    raise RuntimeError("incomplete export")
                exported += expected
                for key, move, depth in RECORD.iter_unpack(data):
                    slot = key & (SIZE-1)
                    # Keep deeper, more frequently encountered positions in conflicting slots.
                    merit = 4096 * depth + round(128 * math.log2(1+n))
                    if merit > rank[slot]:
                        RECORD.pack_into(table, slot*RECORD.size, key, move, depth)
                        rank[slot] = merit
                log.write(json.dumps(dict(state=state, frequency=n, teacher_budget=budget, bestmove=m, exported=expected,
                                          **details), separators=(",", ":"))+"\n")
                log.flush()
                if (index+1) % 25 == 0: print(index+1,"/",len(prefixes),flush=True)
    finally:
        engine.close()
    checkpoint = DIR/"opening.tt.gz"
    with checkpoint.open("wb") as f, gzip.GzipFile(fileobj=f, mode="wb", compresslevel=6, mtime=0) as z:
        for slot, r in enumerate(rank):
            if r:
                z.write(table[slot*RECORD.size:(slot+1)*RECORD.size])
    raw = gzip.decompress(checkpoint.read_bytes())
    (CACHE/"opening.tt").write_bytes(raw)
    summary = dict(positions=len(prefixes), exported=exported, frozen=len(raw)//RECORD.size, compressed_bytes=checkpoint.stat().st_size,
                   raw_bytes=len(raw), sha256=sha(checkpoint), raw_sha256=hashlib.sha256(raw).hexdigest())
    (DIR/"training-result.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(summary, flush=True)


if __name__ == "__main__":
    train()
