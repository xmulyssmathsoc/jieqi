"""Opening policies keyed by the observer's UCI move history."""
import json
from pathlib import Path

INITIAL_FEN = "xxxxkxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXKXXXX w R2A2C2P5N2B2r2a2c2p5n2b2 0 1"
MAX_PLY = 6
POLICY = Path(__file__).with_name("opening.jsonl")


def reflect(token):
    return (chr(ord("i") - (ord(token[0]) - ord("a"))) + token[1]
            + chr(ord("i") - (ord(token[2]) - ord("a"))) + token[3:])


def canonical(tokens):
    original = " ".join(tokens)
    mirror = " ".join(map(reflect, tokens))
    return (mirror, True) if mirror < original else (original, False)


def load(path=POLICY):
    with Path(path).open() as stream:
        return {record["history"]: record["bestmove"]
                for line in stream if line.strip() for record in [json.loads(line)]}


def lookup(position, entries):
    initial, _, moves = position.strip().partition(" moves ")
    if initial not in ("position startpos", "position fen " + INITIAL_FEN):
        return None
    tokens = moves.split()
    if len(tokens) > MAX_PLY:
        return None
    key, reflected = canonical(tokens)
    move = entries.get(key)
    return reflect(move) if reflected and move else move
