#!/usr/bin/env bash
# Reproduce the Linux x86-64 challenger from its immutable, checksum-verified release.
set -euo pipefail
project=$(cd "$(dirname "$0")/../.." && pwd)
dest="${1:-$project/.cache/maskfish-261201}"
mkdir -p "$dest"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
url=https://github.com/nguyenhungitc/maskfish/releases/download/261201/maskfish-ubuntu-x86-64-universal.tar
curl -fLsS --retry 2 "$url" -o "$work/release.tar"
(cd "$work" && sha256sum --check --status <<'SUM'
e33f648f0d7c1ea05612824e0bea03c4e547f2d6dc434ae3ed065de000b59e07  release.tar
SUM
)
tar -C "$work" -xf "$work/release.tar" ./maskfish ./maskfish.nnue ./Copying.txt ./AUTHORS
(cd "$work" && sha256sum --check <<'SUM'
75f0ba382c00ae4c336c3f932cf9d51940ffee7ca4f92df77bda65c941e0f743  maskfish
24dba30eb2dd8fcdbfe96b1705873264759fd175b8c3e1dfc768af73661cbc5b  maskfish.nnue
SUM
)
install -m 755 "$work/maskfish" "$dest/maskfish"
install -m 644 "$work/maskfish.nnue" "$work/Copying.txt" "$work/AUTHORS" "$dest/"
