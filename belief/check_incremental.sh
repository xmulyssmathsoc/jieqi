#!/bin/bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
build="$root/.cache/live-urn"
src="$build/source/abjchess/src"
bin="$build/bin/${ABJ_TIER:-x86-64-avx512icl}"
objs=(tables position eval nnue_small hnnue threats bitboard position_ref)
objects=()
for obj in "${objs[@]}"; do objects+=("$bin/$obj.o"); done
g++ -std=c++20 -O2 -march=native -pthread -I"$src" "$root/belief/check_incremental.cpp" "${objects[@]}" -o "$build/check_incremental"
"$build/check_incremental" "$build/bin/abjchess-20261127.nnue"
