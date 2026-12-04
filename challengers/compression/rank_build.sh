#!/usr/bin/env bash
set -euo pipefail
src_repo=${1:?pinned Maskfish checkout}
dest=${2:?extractor output path}
test "$(git -C "$src_repo" rev-parse HEAD)" = 7b5fc71b8faa4a719245b220faf91e39060a8f44
src=$src_repo/src
mkdir -p "$(dirname "$dest")"
g++ -O3 -DNDEBUG -march=native -std=c++20 -pthread -I"$src" \
    "$(dirname "$0")/rank_afterstates.cpp" "$src"/{position,tables,bitboard,eval,nnue}.cpp \
    "$src"/hnn/{hnnue,threats}.cpp -o "$dest"
