"""Decode AB-JChess 20261127's packed side-to-move TrainRecord."""
import hashlib
import struct

ROW = struct.Struct("<90sB12bhbBHHB")
assert ROW.size == 112
CODES = ".KRNBACPX"
POOL = "RNBACP"
MASK = 2**64 - 1


def shard_seed(campaign, index):
    encoded = f"jieqi-selfplay-v1/{campaign}/{index}".encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "little")


def partition(deal):
    return "validation" if hashlib.sha256(f"fold-v1/{deal}".encode()).digest()[0] < 51 else "train"


def native_deal_seed(shard_seed, index):
    # Upstream selfplay.cpp's SplitMix64 finalizer, before shuffling with mt19937_64.
    x = (shard_seed * 0x100000001B3 + index + 0x9E3779B97F4A7C15) & MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
    return (x ^ (x >> 31)) & MASK


def games(raw):
    if len(raw) % ROW.size:
        raise ValueError("partial training record")
    current = []
    for row in ROW.iter_unpack(raw):
        pieces, side, score, result, flags, ply, move = row[0], row[1], *row[14:19]
        if ply == 0 and current:
            yield current
            current = []
        if side != ply % 2 or len(current) != ply or result not in (-1, 0, 1):
            raise ValueError("bad game boundary, perspective or result")
        if (move & 127) >= 90 or ((move >> 7) & 127) >= 90:
            raise ValueError("bad move")
        if any(p > 24 or (8 < p < 17) for p in pieces):
            raise ValueError("unknown board code")
        if current and result != -current[-1][15]:
            raise ValueError("inconsistent result labels")
        current.append(row)
    if current:
        yield current


def board_text(row):
    return "".join(CODES[p & 15].lower() if p & 16 else CODES[p] for p in row[0])
