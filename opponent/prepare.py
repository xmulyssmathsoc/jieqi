"""Install the publisher's pinned AB-JChess opponent for Linux x86-64."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RELEASE = json.loads((HERE / "release.json").read_text())
BINARY = "abjchess-android-x86_64"


def checked(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def install(dest, supplied_zip):
    files = RELEASE["files"]
    dest.mkdir(parents=True, exist_ok=True)
    if all(checked(dest / name, digest) for name, digest in files.items()):
        return
    with tempfile.TemporaryDirectory(dir=dest) as scratch:
        scratch = Path(scratch)
        archive = supplied_zip or scratch / "release.zip"
        if supplied_zip is None:
            with urllib.request.urlopen(RELEASE["archive_url"], timeout=120) as source:
                with archive.open("wb") as output:
                    shutil.copyfileobj(source, output)
        if not checked(archive, RELEASE["archive_sha256"]):
            raise SystemExit("AB-JChess release ZIP checksum mismatch")
        with zipfile.ZipFile(archive) as zipped:
            for name, digest in files.items():
                with zipped.open(f"{RELEASE['release']}/{name}") as source:
                    with (scratch / name).open("wb") as output:
                        shutil.copyfileobj(source, output)
                if not checked(scratch / name, digest):
                    raise SystemExit(f"Checksum mismatch for {name}")
        (scratch / BINARY).chmod(0o755)
        for name in files:
            os.replace(scratch / name, dest / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=HERE.parent / ".cache" / RELEASE["release"])
    parser.add_argument("--archive", type=Path, help="Use this local copy of the official release ZIP")
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine().lower() not in {"amd64", "x86_64"}:
        parser.error("This runner uses the Linux-compatible x86-64 release executable")
    dest = args.dest.resolve()
    install(dest, args.archive)
    engine = dest / BINARY
    uci = subprocess.check_output([engine, "uci"], text=True, timeout=30)
    bench = subprocess.check_output([engine, "bench", str(RELEASE["bench_depth"])], text=True, timeout=120)
    if f"id name {RELEASE['uci_name']}" not in uci.splitlines():
        raise SystemExit("Unexpected UCI engine identity")
    if f"Nodes searched: {RELEASE['bench_nodes']}" not in bench.splitlines():
        raise SystemExit(f"Upstream benchmark mismatch:\n{bench}")
    print(engine)


if __name__ == "__main__":
    main()
