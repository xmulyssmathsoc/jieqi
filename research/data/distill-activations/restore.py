#!/usr/bin/env python3
"""Restore and verify the original NumPy activation files using Python and zstd."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

ARCHIVE = Path(__file__).resolve().parent


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1 << 20), b''):
            result.update(block)
    return result.hexdigest()


def restore(entry, destination):
    output = destination / entry['name']
    if output.exists():
        if output.stat().st_size == entry['bytes'] and digest(output) == entry['sha256']:
            print(f'{entry["sha256"]}  {output} (verified existing)')
            return
        raise FileExistsError(f'Existing file differs from the archive: {output}')
    command = ['zstd', '-q', '-d', '-c', '--single-thread', '--long=27']
    if entry.get('reference'):
        command.append('--patch-from=' + str(destination / entry['reference']))
    with tempfile.TemporaryDirectory(dir=destination) as work:
        temporary = Path(work) / entry['name']
        with temporary.open('wb') as target:
            child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=target)
            try:
                for part in entry['parts']:
                    data = (ARCHIVE / part['name']).read_bytes()
                    if len(data) != part['bytes'] or hashlib.sha256(data).hexdigest() != part['sha256']:
                        raise ValueError(f'Archive chunk failed verification: {part["name"]}')
                    child.stdin.write(data)
                child.stdin.close()
                if child.wait() != 0:
                    raise RuntimeError(f'zstd could not restore {entry["name"]}')
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()
        if temporary.stat().st_size != entry['bytes'] or digest(temporary) != entry['sha256']:
            raise ValueError(f'Restored {entry["name"]} failed verification')
        os.replace(temporary, output)
    print(f'{entry["sha256"]}  {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ARCHIVE / 'manifest.json').read_text())
    for entry in manifest['files']:
        restore(entry, args.destination)


if __name__ == '__main__':
    main()
