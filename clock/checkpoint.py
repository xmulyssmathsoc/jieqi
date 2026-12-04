"""Write immutable archives of ten finished games while a match is running."""
import argparse
import gzip
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("folder", type=Path)
args = parser.parse_args()
raw = (args.folder / "games.jsonl").read_bytes()
# The append-only runner writes one complete line per finished game.
lines = raw[:raw.rfind(b"\n")+1].splitlines(keepends=True)
for offset in range(0, len(lines)-9, 10):
    archive = args.folder / f"games-{offset+1:03}-{offset+10:03}.jsonl.gz"
    material = b"".join(lines[offset:offset+10])
    if archive.exists():
        if gzip.decompress(archive.read_bytes()) != material:
            raise RuntimeError(f"prior archive differs: {archive}")
    else:
        archive.write_bytes(gzip.compress(material, mtime=0))
        print(archive, flush=True)
