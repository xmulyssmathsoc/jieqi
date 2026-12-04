#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
bundle=artifacts/action-belief
sha256sum --check "$bundle/package.sha256"
python3 opponent/prepare.py "$@"
mkdir -p .cache/action-belief/bin arena/build
candidate=.cache/action-belief/bin/abjchess-x86-64-avx512icl
referee=arena/build/libjieqi_rules.so
restore() {
    local archive=$1 dest=$2 hash=$3 temporary
    if [[ -f "$dest" ]] && [[ "$(sha256sum "$dest" | cut -d' ' -f1)" == "$hash" ]]; then
        return
    fi
    temporary=$(mktemp "${dest}.XXXXXX")
    if ! xz -dc "$archive" > "$temporary" || ! echo "$hash  $temporary" | sha256sum --check --status; then
        rm -f "$temporary"
        return 1
    fi
    chmod 755 "$temporary"
    mv -f "$temporary" "$dest"
}
restore "$bundle/backend.xz" "$candidate" c0a5dedbe8e5b05e98587d284f7be3a3d297b9bd591f25a9d021af8f3185e4e0
restore "$bundle/referee.xz" "$referee" 61c355227f7fcceaab7ae624ca898ea38ec61da5bebb0ef6dcbff2f5ca30062c
ln -sfn ../../AB-JChess-20261127/abjchess-20261127.nnue .cache/action-belief/bin/abjchess-20261127.nnue
chmod +x inference/engine
sha256sum --check "$bundle/runtime.sha256"
