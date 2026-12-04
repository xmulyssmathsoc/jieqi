"""Reconstruct the piece-square-only auxiliary weights by removing the verified JQT1 trailer."""
import argparse
import hashlib
from pathlib import Path
import struct

BASE = "26f4fc895f20f2fd76a0965118782298246fbe0ba70b996badb1b58cffeb6040"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.weights.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE:
        raise ValueError("Expected the raw November 27 release network")
    pos = raw.rfind(b"JQT1THR1")
    if pos < 0:
        raise ValueError("Missing threat-feature trailer")
    rows, width, first, second = struct.unpack_from("<4I", raw, pos + 8)
    if first or second or width != 128 or pos + 24 + rows * width != len(raw):
        raise ValueError("Malformed threat-feature trailer")
    aux = raw[:pos]
    args.output.write_bytes(aux)
    print(hashlib.sha256(aux).hexdigest(), args.output)


if __name__ == "__main__":
    main()
