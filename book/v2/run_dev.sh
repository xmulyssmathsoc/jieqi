#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
suite=experiments/dev-book-v2-50
net=.cache/AB-JChess-20261127/abjchess-20261127.nnue
opponent=.cache/AB-JChess-20261127/abjchess-android-x86_64
engine=.cache/native-abj-policy/bin/abjchess-x86-64-avx512icl
test "$(wc -l < book/v2/opening.jsonl)" -eq 650
mkdir -p "$suite"
python3 -m book.transpose book/v2/opening.jsonl book/v2/policy.jsonl > book/v2/compiled.json
sha256sum "$engine" "$net" "$opponent" book/v2/engine book/v2/policy.jsonl book/play.py book/policy.py > "$suite"/components.sha256
python3 arena/match.py --candidate book/v2/engine --candidate-option EvalFile="$net" \
    --baseline "$opponent" --baseline-option EvalFile="$net" \
    --movetime 50 --pairs 32 --seed 78123 --jobs 1 --hash 16 --out "$suite" > "$suite"/run.log 2>&1
python3 arena/audit.py "$suite" > "$suite"/audit.log
python3 research/summarize.py "$suite" > "$suite"/analysis.json
python3 -m book.coverage "$suite"/games.jsonl book/v2/policy.jsonl > "$suite"/coverage.json
