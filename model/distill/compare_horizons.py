#!/usr/bin/env python3
"""Compare genuine short and deep searches of exactly the same observer positions."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path


def load(path):
    with path.open() as source:
        return {record['i']: record for record in map(json.loads, source)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('short', 'deep', 'out'):
        parser.add_argument('--' + field, type=Path, required=True)
    args = parser.parse_args()
    short, deep = load(args.short), load(args.deep)
    if any(i not in short or row['fen'] != short[i]['fen'] for i, row in deep.items()):
        raise ValueError('Searches must use paired observer positions')
    compared = [i for i in deep if deep[i]['type'] == short[i]['type'] == 'cp']
    report = {'deep_labels': len(deep), 'paired_cp': len(compared),
              'deep_cp': sum(row['type'] == 'cp' for row in deep.values()),
              'deep_mate': sum(row['type'] == 'mate' for row in deep.values()),
              'bestmove_changed': sum(row['move'] != short[i]['move'] for i, row in deep.items()),
              'deep_median_depth': statistics.median(row['depth'] for row in deep.values()),
              'short_median_depth': statistics.median(short[i]['depth'] for i in deep),
              'deep_median_reported_nodes': statistics.median(row['nodes'] for row in deep.values()),
              'short_median_reported_nodes': statistics.median(short[i]['nodes'] for i in deep),
              'median_cp_shift': statistics.median(abs(deep[i]['score'] - short[i]['score']) for i in compared),
              'short_sha256': hashlib.sha256(args.short.read_bytes()).hexdigest(),
              'deep_sha256': hashlib.sha256(args.deep.read_bytes()).hexdigest()}
    print(json.dumps(report, ensure_ascii=False))
    args.out.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
