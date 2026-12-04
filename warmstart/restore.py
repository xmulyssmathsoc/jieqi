"""Restore a portable move-only seed file, checking the committed fingerprint."""
import gzip
import hashlib
import json
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
target = HERE.parent/".cache/warmstart/opening.tt"
target.parent.mkdir(parents=True, exist_ok=True)
meta = json.loads((HERE/"training-result.json").read_text())
z = (HERE/"opening.tt.gz").read_bytes()
if hashlib.sha256(z).hexdigest() != meta["sha256"]:
    raise ValueError("incorrect compressed checkpoint")
data = gzip.decompress(z)
if hashlib.sha256(data).hexdigest() != meta["raw_sha256"] or len(data) != meta["frozen"] * 11:
    raise ValueError("incorrect unpacked checkpoint")
with tempfile.NamedTemporaryFile(dir=target.parent, prefix="tt-", delete=False) as f:
    f.write(data)
Path(f.name).replace(target)
print(target, len(data), "bytes")
