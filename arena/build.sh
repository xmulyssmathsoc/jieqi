#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out="${ARENA_BUILD_DIR:-$PWD/build}"
mkdir -p "$out"
src=referee/native
g++ -O3 -std=c++20 -fPIC -shared -I"$src/include" "$src"/{rules,repetition,chase,c_api}.cpp -o "$out/libjieqi_rules.so"
for test in referee/tests/native/*_test.cpp; do
  exe="$out/$(basename "${test%.cpp}")"
  g++ -O2 -std=c++20 -I"$src/include" "$test" -L"$out" -ljieqi_rules -Wl,-rpath,"$out" -o "$exe"
  "$exe"
done
