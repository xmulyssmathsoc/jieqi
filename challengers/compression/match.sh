#!/usr/bin/env bash
# Apply a student to low-probability chance branches outside the protected root PV.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
student=$(realpath "$1"); shift
out=$1; shift
teacher="$root/.cache/AB-JChess-20261127/abjchess-20261127.nnue"
candidate="$root/.cache/${DUAL_VARIANT:-dualroute}/bin/abjchess-${TIER:-x86-64-avx512icl}"
mkdir -p "$out"
sha256sum "$student" "$teacher" "$candidate" > "$out/input-sha256.txt"
exec python3 arena/match.py \
  --candidate "$candidate" --candidate-option "EvalFile=$teacher" --candidate-option "EvalFileSmall=$student" \
  --candidate-option "ChanceProbeSmall=${PROBE:-1}" --candidate-option "AuxProtectPly=${PROTECT:-3}" \
  --candidate-option "AuxMaxPct=${MAX_PCT:-25}" \
  --baseline "$root/.cache/AB-JChess-20261127/abjchess-android-x86_64" --baseline-option "EvalFile=$teacher" \
  --out "$out" "$@"
