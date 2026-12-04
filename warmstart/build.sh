#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
out="$root/.cache/warmstart"
upstream=${ABJ_SOURCE:-$out/upstream}
if ! test -d "$upstream/.git"; then git clone https://github.com/lxsgx23/AB-JChess.git "$upstream"; fi
mkdir -p "$out/bin"
pin=26ed809bed760f112455f17126983ed5bf1e51bc
git -C "$upstream" archive "$pin" abjchess | tar -xf - -C "$out"
(cd "$out" && patch -p1 < "$root/warmstart/priors.patch")
ln -sfn "$root/.cache/AB-JChess-20261127/abjchess-20261127.nnue" "$out/bin/abjchess-20261127.nnue"
JOBS=1 bash "$out/abjchess/src/isa/build_tier.sh" x86-64-avx512icl "$out/bin" -march=native -mtune=native
