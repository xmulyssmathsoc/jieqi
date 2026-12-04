"""Extract the pinned 256-wide auxiliary network used for inexpensive reveal probes."""
import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

URL = ("https://github.com/lxsgx23/AB-JChess/releases/download/"
       "AB-JChess-20261031/AB-JChess-20261031.zip")
ARCHIVE_HASH = "f62831437df87b6878f07e6dcbe54c30456502248353adca7503f033a0edc974"
NET_HASH = "fdb6245b868bb204cf2b64fc4f8440d7a1e22b73abdd2a13dce180b65b01619e"
NAME = "abjchess-20261030.nnue"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--directory", type=Path, default=Path(".cache/dualsearch"))
    args = parser.parse_args()
    data = args.archive.read_bytes() if args.archive else urlopen(URL, timeout=90).read()
    if hashlib.sha256(data).hexdigest() != ARCHIVE_HASH:
        raise SystemExit("Archive checksum mismatch")
    with ZipFile(BytesIO(data)) as archive:
        net = archive.read("AB-JChess-20261031/" + NAME)
    if hashlib.sha256(net).hexdigest() != NET_HASH:
        raise SystemExit("Auxiliary network checksum mismatch")
    args.directory.mkdir(parents=True, exist_ok=True)
    (args.directory / NAME).write_bytes(net)
    print(NET_HASH, args.directory / NAME)


if __name__ == "__main__":
    main()
