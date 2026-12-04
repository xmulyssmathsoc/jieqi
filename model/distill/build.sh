#!/usr/bin/env bash
set -euo pipefail
source_repo=${1:?Maskfish checkout at 7b5fc71 required}
destination=${2:?path for activation extractor required}
test "$(git -C "$source_repo" rev-parse HEAD)" = 7b5fc71b8faa4a719245b220faf91e39060a8f44
src="$source_repo/src"
mkdir -p "$(dirname "$destination")"
g++ -O3 -DNDEBUG -march=native -std=c++20 -pthread -I"$src" \
  "$(dirname "$0")/activations.cpp" "$src"/{position,tables,bitboard,eval,nnue}.cpp \
  "$src"/hnn/{hnnue,threats}.cpp -o "$destination"
