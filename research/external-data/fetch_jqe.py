#!/usr/bin/env python3
"""Fetch additional upstream game records at one immutable JQE revision."""
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent
COMMIT = '331a6e612a038c4a04cf980f7b9482910fd50078'
REPO = 'https://raw.githubusercontent.com/devinokeefe/jieqi/' + COMMIT + '/'
BATCH = ['exploiter/xpl-xpl1-' + run for run in ('e1-r5','e2-r5','sel-r4','sel-r5','sel-r6')]
BATCH.append('longclock/c300t8-v015g-abjchess')


def main():
    dest = ROOT/'jqe-202610'
    files = [('LICENSE','LICENSE'),('README.md','upstream-README.md'),
             ('results/README.md','records-README.md'),
             ('results/longclock/README.md','longclock/README.md')]
    for run in BATCH:
        names = ['games.jsonl.gz','summary.json'] if run.startswith('exploiter') else ['games.jsonl.gz']
        files.extend(('results/'+run+'/'+name,run+'/'+name) for name in names)
    manifest = []
    for upstream, filename in files:
        url = REPO + upstream
        target = dest / filename
        target.parent.mkdir(exist_ok=True,parents=True)
        data = urllib.request.urlopen(url,timeout=45).read()
        target.write_bytes(data)
        manifest.append({'path':filename,'url':url,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
    (dest/'sources.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(len(files),'pinned files',sum(f['bytes'] for f in manifest),'bytes')


if __name__=='__main__':
    main()
