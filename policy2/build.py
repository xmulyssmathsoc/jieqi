"""Build or package the contextual quiet policy from the exact archived v1 sources."""

import argparse
import gzip
import hashlib
import io
import json
import lzma
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT / 'artifacts/maskfish-policy/corresponding-source.tar.gz'
BASE_SHA = 'c88d43b0245fef3683e68f579b1cf60fa559d3a07ef7e03922486e5b4d3d95fb'
CACHE = ROOT / '.cache/policy2'
RELEASE = HERE / 'release'
EXTRACT_BUILD = '''#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
"${CXX:-c++}" -std=c++20 -O3 -DNDEBUG -march=native -DPOLICY2_TRACE \\
  -ffunction-sections -fdata-sections -Wl,--gc-sections -Isrc \\
  extract.cpp src/tables.cpp src/bitboard.cpp src/position.cpp src/eval.cpp -o tracer
'''


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(path, before, after):
    data = path.read_text()
    if data.count(before) != 1:
        raise ValueError(f'unexpected v1 source in {path.name}: {before}')
    path.write_text(data.replace(before, after))


def weights_header(path):
    values = json.loads(path.read_text())['weights']
    if not values or not all(type(v) is int and -32768 <= v <= 32767 for v in values):
        raise ValueError('weights must be a nonempty sequence of int16 integers')
    lines = [', '.join(map(str, values[i:i+24])) for i in range(0, len(values), 24)]
    return ('#pragma once\n#include <cstdint>\nnamespace jq::policy2 {\n'
            'inline constexpr int16_t learned[] = {\n' + ',\n'.join(lines) + '\n};\n}\n')


def stage(dest, target):
    if sha(BASE) != BASE_SHA:
        raise ValueError('v1 corresponding source digest mismatch')
    with tarfile.open(BASE, 'r:gz') as tar:
        tar.extractall(dest, filter='data')
    src = dest / 'src'
    shutil.copyfile(HERE / 'context.h', src / 'context.h')
    shutil.copyfile(HERE / 'extract.cpp', dest / 'extract.cpp')
    (dest / 'build-tracer.sh').write_text(EXTRACT_BUILD)
    if target == 'tracer':
        return
    replace_once(src / 'search.cpp', '#include "quiet_policy.h"',
                 '#include "quiet_policy.h"\n#include "context.h"\n'
                 'static_assert(std::size(jq::policy2::learned) == jq::policy2::dims);')
    replace_once(src / 'search.cpp', 'policy::score(us, type_of(p.board[from]), from, to)',
                 'policy2::score(p, m)')
    replace_once(src / 'uci.cpp', 'Jieqi quiet policy v1 (Maskfish)',
                 'Jieqi contextual quiet policy v2 (Maskfish)')
    replace_once(dest / 'build.sh', '"native-policy"', '"contextual-policy-v2"')
    shutil.copyfile(HERE / 'weights.json', dest / 'weights.json')
    (src / 'policy2_weights.h').write_text(weights_header(dest / 'weights.json'))


def publish_bytes(path, contents):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(contents)
    os.replace(tmp.name, path)


def package(dest):
    RELEASE.mkdir(parents=True, exist_ok=True)
    engine = dest / 'engine'
    archive = io.BytesIO()
    with gzip.GzipFile(filename='', mode='wb', fileobj=archive, mtime=0) as zipped:
        with tarfile.open(mode='w', fileobj=zipped) as tar:
            for path in sorted(dest.rglob('*')):
                if not path.is_file() or path == engine:
                    continue
                data = path.read_bytes()
                info = tarfile.TarInfo(path.relative_to(dest).as_posix())
                info.size = len(data)
                info.mode = 0o755 if path.suffix == '.sh' else 0o644
                tar.addfile(info, io.BytesIO(data))
    source = RELEASE / 'corresponding-source.tar.gz'
    compressed = RELEASE / 'engine.xz'
    publish_bytes(source, archive.getvalue())
    raw = engine.read_bytes()
    encoded = lzma.compress(raw, preset=6)
    if lzma.decompress(encoded) != raw:
        raise ValueError('compressed engine failed round-trip')
    publish_bytes(compressed, encoded)
    publish_bytes(RELEASE / 'SHA256SUMS', ''.join(f'{sha(p)}  {p.name}\n' for p in (source, compressed)).encode())
    publish_bytes(RELEASE / 'engine.sha256', f'{sha(engine)}  engine\n'.encode())


def build(target):
    CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE) as work:
        work = Path(work)
        stage(work, target)
        name = 'tracer' if target == 'tracer' else 'engine'
        script = 'build-tracer.sh' if target == 'tracer' else 'build.sh'
        subprocess.run(['bash', script], cwd=work, check=True)
        output = work / name
        if target == 'package':
            package(work)
        print(f'{sha(output)}  {CACHE / name}', flush=True)
        os.replace(output, CACHE / name)


def verify():
    """Check the release files, then rebuild using only the source archive."""
    subprocess.run(['sha256sum', '-c', 'SHA256SUMS'], cwd=RELEASE, check=True)
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        with tarfile.open(RELEASE / 'corresponding-source.tar.gz', 'r:gz') as tar:
            tar.extractall(work, filter='data')
        subprocess.run(['bash', 'build.sh'], cwd=work, check=True)
        subprocess.run(['sha256sum', '-c', str(RELEASE / 'engine.sha256')], cwd=work, check=True)
        rebuilt = (work / 'engine').read_bytes()
        if lzma.decompress((RELEASE / 'engine.xz').read_bytes()) != rebuilt:
            raise ValueError('compressed engine differs from the independent rebuild')
        print('Source-only rebuild matches the distributed engine byte for byte.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', choices=('tracer', 'engine', 'package', 'verify'))
    target = parser.parse_args().target
    if target == 'verify':
        verify()
    else:
        build(target)
