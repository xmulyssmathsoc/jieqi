"""Audit hashes, public-board transitions and inventories in native selfplay shards."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from selfplay.records import games, native_deal_seed, partition, shard_seed

START = bytes([8,8,8,8,1,8,8,8,8] + [0]*9 + [0,8,0,0,0,0,0,8,0] +
              [8,0,8,0,8,0,8,0,8] + [0]*18 + [24,0,24,0,24,0,24,0,24] +
              [0,24,0,0,0,0,0,24,0] + [0]*9 + [24,24,24,24,17,24,24,24,24])


def audit_game(game):
    if game[0][0] != START or tuple(game[0][2:14]) != (2,2,2,2,2,5)*2:
        raise ValueError("initial observation mismatch")
    for i,r in enumerate(game):
        src, dst = r[18] & 127, (r[18] >> 7) & 127
        board = r[0]
        mover, victim = board[src], board[dst]
        if (not mover or mover >> 4 != r[1] or victim and victim >> 4 == r[1]
                or bool(victim) != bool(r[16] & 2) or ((mover & 15) == 8) != bool(r[16] & 4)):
            raise ValueError("origin, side, or transition flags disagree")
        for side in range(2):
            pools = r[2+6*side:8+6*side]
            n_dark = board.count(8+16*side)
            if (any(not 0 <= n <= mx for n,mx in zip(pools,(2,2,2,2,2,5))) or sum(pools) < n_dark
                    or (side != r[1] and sum(pools) != n_dark)):
                raise ValueError("observer inventory inconsistent with capturer-only visibility")
        if i+1 < len(game):
            nxt = game[i+1][0]
            piece = nxt[dst]
            if mover & 15 == 8:
                if piece >> 4 != r[1] or not 2 <= (piece & 15) <= 7:
                    raise ValueError("invalid public reveal")
            elif piece != mover:
                raise ValueError("unexpected revealed-mover change")
            copy = bytearray(board)
            copy[src], copy[dst] = 0,piece
            if copy != nxt:
                raise ValueError("unrelated public square changed")
            if game[i+1][19] != (0 if victim else min(255,r[19]+1)):
                raise ValueError("no-capture clock mismatch")


def audit(shards):
    config=json.loads((shards/"config.json").read_text())
    deals=set()
    counts=Counter()
    for shard in sorted(shards.glob("shard-*")):
        meta=json.loads((shard/"games.json").read_text())
        expected_seed=shard_seed(config["campaign"],meta["shard"])
        if meta["seed"] != str(expected_seed) or shard.name != f"shard-{meta['shard']:04d}":
            raise ValueError("shard seed disagrees with its campaign")
        data=gzip.decompress((shard/"observations.bin.gz").read_bytes())
        if hashlib.sha256(data).hexdigest() != meta["raw_sha256"]:
            raise ValueError("decompressed hash mismatch")
        if len(meta["games"]) != config["games_per_shard"]:
            raise ValueError("incorrect game count")
        offset=0
        for index,(game, info) in enumerate(zip(games(data),meta["games"],strict=True)):
            expected_deal=native_deal_seed(expected_seed,index)
            if (info["deal"] != str(expected_deal) or info["partition"] != partition(expected_deal)
                    or info["index"] != index or info["offset_records"] != offset):
                raise ValueError("invalid per-game seed, split or offset")
            offset+=len(game)
            if info["deal"] in deals or len(game)!=info["plies"] or game[0][15]!=info["red_result"]:
                raise ValueError("duplicate deal or incorrect game metadata")
            deals.add(info["deal"])
            audit_game(game)
            counts["games"]+=1
            counts["records"]+=len(game)
            counts[info["partition"]+"_games"]+=1
            counts[{1:"red_wins",0:"draws",-1:"black_wins"}[info["red_result"]]]+=1
    return dict(counts)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("shards",type=Path)
    print(json.dumps(audit(p.parse_args().shards),indent=2))
