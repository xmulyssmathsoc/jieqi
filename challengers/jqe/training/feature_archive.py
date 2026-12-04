"""Losslessly restore or pack the 512 native integer JQE features of each training input."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

HERE=Path(__file__).resolve().parent/"data"/"qat-inputs"


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def pack(src):
    a=np.load(src,mmap_mode="r")
    if a.shape!=(139306,512) or a.dtype!=np.dtype("u1"):
        raise ValueError("Wrong JQE features")
    HERE.mkdir(exist_ok=True,parents=True)
    record=dict(shape=list(a.shape),dtype="uint8",npy_sha256=sha(src.read_bytes()),blocks=[])
    for i,start in enumerate(range(0,len(a),20000)):
        raw=a[start:start+20000]
        blob=subprocess.run(["zstd","--single-thread","-5","-q","-c"],input=raw.T.tobytes(),stdout=subprocess.PIPE,check=True).stdout
        if len(blob)>7*2**20: raise ValueError("Chunk exceeds Git transport size")
        f=HERE/f"input-{i:02d}.zst"
        with tempfile.NamedTemporaryFile(dir=src.parent,delete=False) as tmp:
            tmp.write(blob)
        os.replace(tmp.name,f)
        record["blocks"].append(dict(file=f.name,start=start,rows=len(raw),encoded_sha256=sha(blob),
                                     decoded_sha256=sha(raw.tobytes()),bytes=len(blob)))
    (HERE/"manifest.json").write_text(json.dumps(record,indent=2)+"\n")


def restore(dest):
    record=json.loads((HERE/"manifest.json").read_text())
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as tmp:
        name=Path(tmp.name)
    try:
        a=np.lib.format.open_memmap(name,mode="w+",dtype="u1",shape=tuple(record["shape"]))
        pos=0
        for b in record["blocks"]:
            blob=(HERE/b["file"]).read_bytes()
            if sha(blob)!=b["encoded_sha256"] or b["start"]!=pos:
                raise ValueError("Damaged or unordered compressed inputs")
            raw=subprocess.run(["zstd","-dq","-c"],input=blob,stdout=subprocess.PIPE,check=True).stdout
            rows=np.frombuffer(raw,"u1").reshape(512,b["rows"]).T
            if sha(rows.tobytes())!=b["decoded_sha256"]:raise ValueError("Damaged uint8 rows")
            a[pos:pos+len(rows)]=rows
            pos+=len(rows)
        a.flush()
        del a
        if pos!=record["shape"][0] or sha(name.read_bytes())!=record["npy_sha256"]:
            raise ValueError("Complete native JQE feature file differs")
        os.replace(name,dest)
        print(record["shape"],record["npy_sha256"])
    finally:
        name.unlink(missing_ok=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--pack",type=Path)
    g.add_argument("--restore",type=Path)
    a=p.parse_args()
    if a.pack:pack(a.pack)
    else:restore(a.restore)
