"""Reconstruct observer keys, check a frozen prior against the legal moves and measure static coverage."""
from collections import Counter
import gzip
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"arena"))
from match import Color, LIB, NativeRules, Setup, square
from jieqi.setup import coordinate

MASK = (1 << 64) - 1
PIECES = ".KRNBACPX"
URN = "RNBACP"


def keys():
    state = 0x6A6965716931
    while True:
        state = (state + 0x9E3779B97F4A7C15) & MASK
        z = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        yield z ^ (z >> 31)


stream = keys()
PIECE_KEYS = [[next(stream) for _ in range(90)] for _ in range(32)]
SIDE_KEY = next(stream)
URN_KEYS = [[[next(stream) for _ in range(8)] for _ in URN] for _ in range(2)]


def key(board, side, hands):
    k = SIDE_KEY if side else 0
    for i, p in enumerate(board):
        if p != ".":
            k ^= PIECE_KEYS[PIECES.index(p.upper()) | (16 if p.islower() else 0)][i]
    for c, hand in enumerate(hands):
        for t, n in enumerate(hand):
            k ^= URN_KEYS[c][t][n]
    return k


def measure(games):
    src = ROOT/"warmstart"
    db = {}
    occupied = set()
    for k, code, depth in struct.iter_unpack("<QHB", gzip.decompress((src/"opening.tt.gz").read_bytes())):
        slot = k & ((1 << 20)-1)
        if slot in occupied or depth < 2:
            raise ValueError("invalid checkpoint")
        occupied.add(slot)
        db[k] = coordinate(code & 127) + coordinate((code >> 7) & 127)
    prefixes = {json.loads(s)["state"] for s in (src/"searches.jsonl").read_text().splitlines()}
    rules = NativeRules(LIB)
    first = [p.code() if p else "." for p in Setup.from_seed(1).board]
    seen = Counter()
    for line in games.read_text().splitlines():
        g = json.loads(line)
        hands = [[[2,2,2,2,2,5] for _ in range(2)] for viewer in range(2)]
        history = [[], []]
        board = first.copy()
        for ply, ev in enumerate(g["moves"]):
            a = ply % 2
            if g["red" if not a else "black"] == "candidate":
                k = key(board,a,hands[a])
                seen["candidate_positions"] += 1
                if k in db:
                    if db[k] not in rules.legal_moves("".join(board), Color.BLACK if a else Color.RED):
                        raise ValueError("checkpoint suggested an illegal move")
                    seen["position_in_frozen_checkpoint"] += 1
                    if " ".join(history[a]) not in prefixes:
                        seen["subtree_only_or_transposed"] += 1
                    seen["frozen_prior_equals_played_move"] += db[k] == ev["public"][:4]
            public, private = ev["public"], ev["capturer_only"]
            history[a].append(public+private)
            history[1-a].append(public)
            i, j = square(public[:2]), square(public[2:4])
            if len(public) == 5:
                for viewer in range(2):
                    hands[viewer][a][URN.index(public[4].upper())] -= 1
                board[j] = public[4]
            else:
                board[j] = board[i]
            board[i] = "."
            if private:
                hands[a][1-a][URN.index(private.upper())] -= 1
    # Root key must be learned by all configurations trained on startpos.
    if key(first, 0, [[2,2,2,2,2,5]]*2) not in db:
        raise ValueError("startpos key mismatch")
    return dict(seen)


if __name__ == "__main__":
    print(json.dumps(measure(Path(sys.argv[1])), indent=2))
