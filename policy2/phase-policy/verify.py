"""Verify released weights, regenerate all scores, and rebuild only from the release."""
import hashlib
import json
import lzma
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
RELEASE = HERE / 'release'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify():
    training = json.loads((HERE/'fit.json').read_text())
    if sha((HERE/'weights.json').read_bytes()) != training['model_sha256']:
        raise ValueError('Weight digest differs')
    raw = subprocess.check_output(['zstd','-dqc',HERE/'deep-choices.bin.zst'])
    if sha(raw) != training['deep_sha256']:
        raise ValueError('Extracted high-budget decisions differ')
    subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=RELEASE,check=True)
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        with tarfile.open(RELEASE/'corresponding-source.tar.gz') as tar:
            tar.extractall(tmp,filter='data')
        if (tmp/'phase-weights.json').read_bytes() != (HERE/'weights.json').read_bytes():
            raise ValueError('Source release has different weights')
        subprocess.run(['c++','-std=c++20','-O2','-DPOLICY2_TRACE','-I',tmp/'src',
                        '-I',HERE.parent,HERE/'score_test.cpp','-o',tmp/'check'],check=True)
        subprocess.run([tmp/'check'],check=True)
        subprocess.run(['bash','build.sh'],cwd=tmp,check=True)
        engine = (tmp/'engine').read_bytes()
        if engine != lzma.decompress((RELEASE/'engine.xz').read_bytes()):
            raise ValueError('Source-only build differs from release')
        subprocess.run(['sha256sum','-c',RELEASE/'engine.sha256'],cwd=tmp,check=True)


if __name__=='__main__':
    verify()
