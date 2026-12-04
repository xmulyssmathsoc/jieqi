"""Lossless chunked archive for fixed-width native revealed-quiet afterstate rows."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
RECORD_BYTES = 800
ROWS_PER_BLOCK = 20000
MAX_FILE_SIZE = 7 * 1024 * 1024
EXPECTED_SHA = "520833d8edbd7386d9cbfe5cad976fa6dee67853b94796d0b403b3d5d29e98b4"


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def coded_rows(raw):
    n, rem = divmod(len(raw), RECORD_BYTES)
    if rem or not n:
        raise ValueError("Invalid native record boundary")
    columns = np.frombuffer(raw, dtype="u1").reshape(n, RECORD_BYTES).T.tobytes()
    compressed = subprocess.run(["zstd", "--single-thread", "-5", "-q", "-c"], input=columns,
                                stdout=subprocess.PIPE, check=True).stdout
    if len(compressed) > MAX_FILE_SIZE:
        if n == 1:
            raise ValueError("One row exceeds the publication limit")
        cut = (n // 2) * RECORD_BYTES
        yield from coded_rows(raw[:cut])
        yield from coded_rows(raw[cut:])
    else:
        yield raw, compressed


def write_atomically(dest, value):
    cache = HERE.parents[2] / ".cache" / "rank-archive-write"
    cache.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as f:
        f.write(value)
        tmp = f.name
    os.replace(tmp, dest)


def pack(source):
    sums = hashlib.sha256()
    blocks = []
    offset = 0
    with source.open("rb") as f:
        while raw := f.read(ROWS_PER_BLOCK * RECORD_BYTES):
            sums.update(raw)
            for original, encoded in coded_rows(raw):
                name = f"block-{len(blocks):04d}.zst"
                n = len(original) // RECORD_BYTES
                dest = HERE / name
                if not dest.exists() or digest(dest.read_bytes()) != digest(encoded):
                    write_atomically(dest, encoded)
                item = dict(file=name, first_row=offset, rows=n, native_bytes=len(original),
                            archive_bytes=len(encoded), native_sha256=digest(original),
                            archive_sha256=digest(encoded))
                blocks.append(item)
                offset += n
                print(name, n, len(encoded), flush=True)
    if sums.hexdigest() != EXPECTED_SHA:
        raise ValueError("Input differs from the generated training stream")
    record = dict(schema=1, codec="zstd -5, single-thread; 800 byte columns in order per block",
                  native_row_bytes=RECORD_BYTES, native_rows=offset, native_bytes=offset*RECORD_BYTES,
                  native_sha256=sums.hexdigest(), archive_bytes=sum(b["archive_bytes"] for b in blocks),
                  blocks=blocks)
    write_atomically(HERE / "manifest.json", (json.dumps(record, indent=2) + "\n").encode())


def restore(output=None):
    record = json.loads((HERE / "manifest.json").read_text())
    if record["native_sha256"] != EXPECTED_SHA or record["native_row_bytes"] != RECORD_BYTES:
        raise ValueError("Unrecognized archive")
    if output:
        output.parent.mkdir(exist_ok=True, parents=True)
        sink = tempfile.NamedTemporaryFile(dir=output.parent, delete=False)
    else:
        sink = None
    sums = hashlib.sha256()
    offset = 0
    try:
        for i, b in enumerate(record["blocks"]):
            if b["file"] != f"block-{i:04d}.zst" or b["first_row"] != offset:
                raise ValueError("Wrong chunk name or order")
            blob = (HERE / b["file"]).read_bytes()
            if len(blob) != b["archive_bytes"] or len(blob) > MAX_FILE_SIZE or digest(blob) != b["archive_sha256"]:
                raise ValueError(f"Damaged archive block {i}")
            column = subprocess.run(["zstd", "-dq", "-c"], input=blob, stdout=subprocess.PIPE, check=True).stdout
            raw = np.frombuffer(column, dtype="u1").reshape(RECORD_BYTES, b["rows"]).T.tobytes()
            if len(raw) != b["native_bytes"] or digest(raw) != b["native_sha256"]:
                raise ValueError(f"Wrong native bytes at block {i}")
            if sink:
                sink.write(raw)
            sums.update(raw)
            offset += b["rows"]
        if sums.hexdigest() != EXPECTED_SHA or offset != record["native_rows"] or offset*RECORD_BYTES != record["native_bytes"]:
            raise ValueError("Complete stream checksum mismatch")
        if sink:
            sink.close()
            os.replace(sink.name, output)
        print(offset, "rows;", offset*RECORD_BYTES, "bytes;", sums.hexdigest())
    finally:
        if sink:
            sink.close()
            Path(sink.name).unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ops = ap.add_mutually_exclusive_group(required=True)
    ops.add_argument("--pack", type=Path, metavar="RANK.BIN")
    ops.add_argument("--restore", type=Path, metavar="RANK.BIN")
    ops.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.pack:
        pack(a.pack)
    else:
        restore(a.restore)


if __name__ == "__main__":
    main()
