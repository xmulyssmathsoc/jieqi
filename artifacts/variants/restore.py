"""Restore one exact experimental network from a verified AB-JChess baseline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path, default=HERE.parents[1] / ".cache/AB-JChess-20261127/abjchess-20261127.nnue")
    args = parser.parse_args()
    manifest = json.loads((HERE / "models.json").read_text())
    if args.name not in manifest["models"]:
        parser.error("Unknown model. Choices are " + ", ".join(manifest["models"]))
    if digest(args.base) != manifest["base_sha256"]:
        raise ValueError("Incorrect base network")
    model = manifest["models"][args.name]
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        patch = Path(directory) / "delta.zst"
        patch.write_bytes(b"".join((HERE / part).read_bytes() for part in model["parts"]))
        if digest(patch) != model["archive_sha256"]:
            raise ValueError("Incorrect model archive")
        pending = Path(directory) / "model"
        subprocess.run(["zstd", "-q", "-d", f"--patch-from={args.base}", str(patch), "-o", str(pending)], check=True)
        if pending.stat().st_size != model["bytes"] or digest(pending) != model["sha256"]:
            raise ValueError("Restored model verification failed")
        os.replace(pending, args.output)
    print(f"{args.output} {model['sha256']}")


if __name__ == "__main__":
    main()
