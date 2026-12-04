#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
build=${BUILD:-"$root/.cache/native-abj"}
source_tree=${ABJ_SOURCE:-"$build/source"}
pin=26ed809bed760f112455f17126983ed5bf1e51bc
build=$(realpath -m "$build")
mkdir -p "$build"
if [[ ! -d "$source_tree/.git" ]]; then
    git clone https://github.com/lxsgx23/AB-JChess.git "$source_tree"
    git -C "$source_tree" checkout --detach "$pin"
fi
test "$(git -C "$source_tree" rev-parse HEAD)" = "$pin"
git -C "$source_tree" diff --quiet HEAD -- abjchess/src
net=${NET:-"$root/.cache/AB-JChess-20261127/abjchess-20261127.nnue"}
test -s "$net"
tier=x86-64-avx512icl
mkdir -p "$build/bin"
ln -sfn "$(realpath "$net")" "$build/bin/abjchess-20261127.nnue"
export JOBS=1
source_for_build="$source_tree"
flags=(-march=native -mtune=native)
if [[ "${LAZY_BITBOARDS:-0}" = 1 ]]; then
    source_for_build="$build/patched"
    mkdir -p "$source_for_build/abjchess"
    cp -R "$source_tree/abjchess/src" "$source_for_build/abjchess/"
    (cd "$source_for_build" && patch --batch --forward -p1 <"$root/native/lazy-bitboards.patch")
    flags+=(-DJIEQI_LAZY_BITBOARDS)
    if [[ "${QUIET_POLICY:-0}" = 1 ]]; then
        cp "$root/model/policy/quiet_policy.h" "$source_for_build/abjchess/src/"
        python3 "$root/native/embed_policy.py" "$root/model/policy/order.json" "$source_for_build/abjchess/src/policy_weights.h"
        (cd "$source_for_build" && patch --batch --forward -p1 <"$root/native/learned-order.patch")
    fi
fi
script="$source_for_build/abjchess/src/isa/build_tier.sh"
PGO=gen bash "$script" "$tier" "$build/bin" "${flags[@]}"
# Bench invokes all six representative public positions, including revealed endgames.
# Keep its exact profile when the upstream build script replaces the object directory.
"$build/bin/abjchess-$tier" bench 12
mkdir -p "$build/profile"
cp -a "$build/bin/$tier/pgo/." "$build/profile"
PGO="use:$build/profile" bash "$script" "$tier" "$build/bin" "${flags[@]}"
"$build/bin/abjchess-$tier" bench 12
