#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
default_cache=dualsearch
if [[ "${QGATE:-0}" == 1 ]]; then ANCHORED=1; fi
if [[ "${ANCHORED:-0}" == 1 ]]; then ROUTING=1; fi
if [[ "${ROUTING:-0}" == 1 ]]; then default_cache=dualroute; fi
if [[ "${ANCHORED:-0}" == 1 ]]; then default_cache=dualanchor; fi
if [[ "${QGATE:-0}" == 1 ]]; then default_cache=dualqgate; fi
if [[ "${LAZY_BITBOARDS:-0}" == 1 ]]; then default_cache=$default_cache-lazy; fi
if [[ "${QUIET_POLICY:-0}" == 1 ]]; then default_cache=$default_cache-quiet; fi
if [[ "${PROFILED:-0}" == 1 ]]; then default_cache=$default_cache-pgo; fi
build="${DUAL_BUILD:-$root/.cache/$default_cache}"
source="${ABJ_SOURCE:-$build/upstream}"
pin=26ed809bed760f112455f17126983ed5bf1e51bc
mkdir -p "$build/src"
if [[ ! -d "$source/.git" ]]; then
    git clone https://github.com/lxsgx23/AB-JChess.git "$source"
fi
# Export exactly the pinned revision even when the local checkout is on a different branch.
git -C "$source" archive "$pin:abjchess/src" | tar -x -C "$build/src"
(
    cd "$build/src"
    patch --batch -p1 < "$here/auxiliary.patch"
    if [[ "${LAZY_BITBOARDS:-0}" == 1 ]]; then
        patch --batch -p3 < "$root/native/lazy-bitboards.patch"
    fi
    if [[ "${QUIET_POLICY:-0}" == 1 ]]; then
        cp "$root/model/policy/quiet_policy.h" .
        python3 "$root/native/embed_policy.py" "$root/model/policy/order.json" policy_weights.h
        # Apply the original policy's search changes, retaining this engine's UCI identity.
        awk '/^--- a\/abjchess\/src\/uci.cpp/ {exit} {print}' "$root/native/learned-order.patch" | patch --batch -p3
    fi
    # Compile the same evaluator a second time with its own weights, dimensions and Finny cache.
    if [[ "${ROUTING:-0}" == 1 ]]; then
        patch --batch -p1 < "$root/challengers/compression/routing.patch"
        python3 "$root/challengers/compression/share_types.py" "$build/src"
        if [[ "${ANCHORED:-0}" == 1 ]]; then patch --batch -p1 < "$root/challengers/compression/anchor.patch"; fi
        if [[ "${QGATE:-0}" == 1 ]]; then patch --batch -p1 < "$root/challengers/compression/qgate.patch"; fi
    else
        sed 's/jq::hnn/jq::aux_hnn/g' hnnue.h > aux_hnn.h
        sed -e 's/jq::hnn/jq::aux_hnn/g' -e 's/"hnnue.h"/"aux_hnn.h"/' hnnue.cpp > aux_hnn.cpp
    fi
    flags=()
    if [[ "${LAZY_BITBOARDS:-0}" == 1 ]]; then flags+=(-DJIEQI_LAZY_BITBOARDS); fi
    if [[ "${VERIFY_DUAL:-0}" == 1 ]]; then flags+=(-DJQ_VERIFY_DUAL); fi
    tier=${TIER:-x86-64-avx512icl}
    export JOBS=${JOBS:-1}
    if [[ "${PROFILED:-0}" == 1 ]]; then
        teacher=${PROFILE_TEACHER:-"$root/.cache/AB-JChess-20261127/abjchess-20261127.nnue"}
        student=${PROFILE_STUDENT:-"$root/.cache/distilled/student-384-full.nnue"}
        games=${PROFILE_GAMES:-"$root/experiments/dev-mask-tuned-50/games.jsonl"}
        test -s "$teacher" && test -s "$student" && test -s "$games"
        PGO=gen bash isa/build_tier.sh "$tier" "$build/bin" "${flags[@]}"
        options=()
        if [[ "${ANCHORED:-0}" == 1 ]]; then options+=(--option AuxAnchor=75 --option AuxAnchorPly=6); fi
        if [[ "${QGATE:-0}" == 1 ]]; then options+=(--option AuxQMargin=220); fi
        python3 "$root/challengers/compression/bench.py" "$games" "$build/profile-bench.json" \
            --engine "$build/bin/abjchess-$tier" --teacher "$teacher" --student "$student" \
            --depth 11 "${options[@]}"
        mkdir -p "$build/profile"
        cp -a "$build/bin/$tier/pgo/." "$build/profile"
        PGO="use:$build/profile" bash isa/build_tier.sh "$tier" "$build/bin" "${flags[@]}"
    else
        NOLTO=1 bash isa/build_tier.sh "$tier" "$build/bin" "${flags[@]}"
    fi
)
