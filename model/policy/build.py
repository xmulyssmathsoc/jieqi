#!/usr/bin/env python3
"""Build the learned quiet-move policy into a pinned native Maskfish search."""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

REVISION = '7b5fc71b8faa4a719245b220faf91e39060a8f44'
URL = 'https://github.com/nguyenhungitc/maskfish.git'
HERE = Path(__file__).resolve().parent
SOURCES = ('tables', 'bitboard', 'position', 'eval', 'nnue', 'hnn/hnnue', 'hnn/threats',
           'search', 'main', 'uci', 'selfplay', 'embedded_policy')


def replace(path, before, after):
    s = path.read_text()
    if s.count(before) != 1:
        raise ValueError(f'expected one occurrence of {before!r} in {path}')
    path.write_text(s.replace(before, after))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, help='local Git checkout containing pinned Maskfish revision')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--cxx', default=os.environ.get('CXX', 'g++'))
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        tree = Path(folder)
        work = tree / 'maskfish'
        subprocess.run(['git', 'clone', '--quiet', '--no-checkout', '--',
                        args.source.resolve() if args.source else URL, work], check=True)
        subprocess.run(['git', '-C', work, 'checkout', '--quiet', '--detach', REVISION], check=True)
        src = work / 'src'
        weights = json.loads((HERE / 'order.json').read_text())
        assert len(weights['weights']) == 2248 and weights['scale'] == 256
        (src / 'policy_weights.h').write_text(
            'namespace jq::policy { inline constexpr int weights[] = {' +
            ','.join(map(str, weights['weights'])) + '}; }\n')
        shutil.copy2(HERE / 'quiet_policy.h', src)
        replace(src/'search.cpp', '#include "search.h"', '#include "search.h"\n#include "quiet_policy.h"')
        replace(src/'search.cpp', 'int P_AspDelta = 29;',
                'int P_PolicyWeight = 2048;\nint P_AspDelta = 29;')
        replace(src/'search.cpp', '{"AspDelta", &P_AspDelta', '{"PolicyWeight", &P_PolicyWeight, 0, 8192}, {"AspDelta", &P_AspDelta')
        replace(src/'search.cpp', 'else scores[i] = quiet_stat(us, m, pidx16(p.board[from_sq(m)]), ply);',
                '''else {
            const int from = from_sq(m);
            scores[i] = quiet_stat(us, m, pidx16(p.board[from]), ply);
            if (P_PolicyWeight)
                scores[i] += P_PolicyWeight * policy::score(us, type_of(p.board[from]), from, to) / 256;
        }''')
        replace(src/'uci.cpp', 'id name Maskfish 0.1', 'id name Jieqi quiet policy v1 (Maskfish)')
        (src/'embedded_policy.cpp').write_text('#include "embedded.h"\nnamespace jq { EmbeddedNet embedded_net() { return {}; } }\n')
        command = [args.cxx, '-std=c++20', '-O3', '-DNDEBUG', '-march=native',
                   '-DMASKFISH_BUILD="native-policy"', '-pthread', '-I', str(src)]
        args.out.parent.mkdir(exist_ok=True, parents=True)
        build = tree / 'engine'
        subprocess.run(command + [str(src / (name + '.cpp')) for name in SOURCES] + ['-o', build], check=True)
        shutil.copy2(build, args.out)


if __name__ == '__main__':
    main()
