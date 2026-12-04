#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
default_cache=dualsearch
if [[ "${ROUTING:-0}" == 1 ]]; then default_cache=dualroute; fi
if [[ "${ANCHORED:-0}" == 1 ]]; then default_cache=dualanchor; fi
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
    # Compile the same evaluator a second time with its own weights, dimensions and Finny cache.
    if [[ "${ROUTING:-0}" == 1 ]]; then
        patch --batch -p1 < "$root/challengers/compression/routing.patch"
        python3 "$root/challengers/compression/share_types.py" "$build/src"
        if [[ "${ANCHORED:-0}" == 1 ]]; then patch --batch -p1 < "$root/challengers/compression/anchor.patch"; fi
    else
        sed 's/jq::hnn/jq::aux_hnn/g' hnnue.h > aux_hnn.h
        sed -e 's/jq::hnn/jq::aux_hnn/g' -e 's/"hnnue.h"/"aux_hnn.h"/' hnnue.cpp > aux_hnn.cpp
    fi
    flags=()
    if [[ "${VERIFY_DUAL:-0}" == 1 ]]; then flags+=(-DJQ_VERIFY_DUAL); fi
    JOBS="${JOBS:-1}" NOLTO=1 bash isa/build_tier.sh "${TIER:-x86-64-avx512icl}" "$build/bin" "${flags[@]}"
)
