"""Build the phase-conditioned Maskfish executable and corresponding-source release."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import build as archive


def package():
    archive.RELEASE = HERE / 'release'
    expected = json.loads((HERE / 'fit.json').read_text())['model_sha256']
    if archive.sha(HERE / 'weights.json') != expected or archive.sha(archive.BASE) != archive.BASE_SHA:
        raise ValueError('Model or base source archive changed')
    weights = json.loads((HERE / 'weights.json').read_text())['weights']
    if len(weights) != 5448 or any(not isinstance(w, int) or abs(w) >= 4096 for w in weights):
        raise ValueError('Unexpected dimensions or table range')
    with TemporaryDirectory() as tmp:
        dest = Path(tmp)
        with tarfile.open(archive.BASE) as tar:
            tar.extractall(dest, filter='data')
        shutil.copyfile(HERE / 'phase_policy.h', dest / 'src/phase_policy.h')
        shutil.copyfile(HERE / 'weights.json', dest / 'phase-weights.json')
        header = dest / 'src/policy_weights.h'
        lines = [', '.join(map(str, weights[i:i+24])) for i in range(0,len(weights),24)]
        header.write_text('namespace jq::policy { inline constexpr int weights[] = {\n' +
                          ',\n'.join(lines) + '\n}; }\n')
        source = dest / 'src/search.cpp'
        archive.replace_once(source, '#include "quiet_policy.h"', '#include "phase_policy.h"')
        archive.replace_once(source, 'policy::score(us, type_of(p.board[from]), from, to)',
                             'policy::phase_score(us, type_of(p.board[from]), from, to, p.darkCount[RED] + p.darkCount[BLACK])')
        archive.replace_once(dest / 'src/uci.cpp', 'Jieqi quiet policy v1 (Maskfish)', 'Jieqi phase policy v3 (Maskfish)')
        archive.replace_once(dest / 'build.sh', '"native-policy"', '"phase-policy-v3"')
        subprocess.run(['bash', 'build.sh'], cwd=dest, check=True)
        archive.package(dest)
        runtime = archive.ROOT / '.cache/phase-policy/engine'
        runtime.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dest / 'engine', runtime)
        print(archive.sha(runtime), runtime)


if __name__ == '__main__':
    package()
