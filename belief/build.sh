#!/bin/bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
variant=${BELIEF_MODEL:-stratified}
case "$variant" in
  stratified) build="$root/.cache/belief-build"; patcher=prepare_source.py ;;
  covariance) build="$root/.cache/reveal-covariance"; patcher=prepare_covariance.py ;;
  capture-calibrated) build="$root/.cache/capture-calibrated"; patcher=prepare_information.py ;;
  private) build="$root/.cache/capture-voi"; patcher=prepare_information.py ;;
  posterior) build="$root/.cache/live-urn"; patcher=prepare_posterior.py ;;
  calibrated) build="$root/.cache/calibrated-urn"; patcher=prepare_posterior.py ;;
  *) echo "Unknown model $variant" >&2; exit 2 ;;
esac
pin=26ed809bed760f112455f17126983ed5bf1e51bc
upstream=${ABJ_SOURCE:-"$build/upstream"}
mkdir -p "$build/source" "$build/bin"
if [[ ! -d "$upstream/.git" ]]; then
  git clone https://github.com/lxsgx23/AB-JChess.git "$upstream"
fi
git -C "$upstream" archive "$pin" | tar -x -C "$build/source"
python3 "$root/belief/$patcher" "$build/source"
if [[ "$variant" = capture-calibrated ]]; then
  python3 "$root/belief/prepare_capture_calibration.py" "$build/source"
fi
if [[ "$variant" = calibrated ]]; then
  python3 "$root/belief/prepare_source.py" "$build/source"
  python3 "$root/belief/prepare_gate.py" "$build/source"
fi
ln -sfn "$root/.cache/AB-JChess-20261127/abjchess-20261127.nnue" "$build/bin/abjchess-20261127.nnue"
tuning=(-march=native -mtune=native)
if [[ -n "${ABJ_TIER:-}" ]]; then
  tuning=()
fi
JOBS=1 bash "$build/source/abjchess/src/isa/build_tier.sh" "${ABJ_TIER:-x86-64-avx512icl}" "$build/bin" "${tuning[@]}"
