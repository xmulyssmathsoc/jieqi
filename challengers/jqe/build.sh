#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
out="$root/.cache/jqe"
mkdir -p "$out"
tar -xzf "$root/challengers/jqe/upstream-src.tar.gz" -C "$out"
src="$out/engine/src"
c++ -std=c++20 -O3 -DNDEBUG -march=native -pthread -I"$src" \
    "$src/tables.cpp" "$src/position.cpp" "$src/eval.cpp" \
    "$src/nnue.cpp" "$src/search.cpp" "$src/main.cpp" \
    "$src/uci.cpp" "$src/selfplay.cpp" -o "$out/jqe"
