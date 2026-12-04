"""Cross-check live observation extraction, private suffix redaction and training split."""
import hashlib
import json
from extract import OUT, ROOT, extract
from player import state

dataset=json.loads((OUT/"dataset.json").read_text())
events=[json.loads(l) for l in (OUT/"events.jsonl").read_text().splitlines()]
splits={}
for e in events:
    if splits.setdefault(e["seed"],e["split"])!=e["split"]: raise ValueError("deal leakage")
checked=0
for path,spec in dataset["sources"].items():
    raw=(ROOT/path/"games.jsonl").read_bytes()[:spec["bytes"]]
    if hashlib.sha256(raw).hexdigest()!=spec["sha256"]: raise ValueError("source mismatch")
    for row in map(json.loads,raw.splitlines()):
        if row["result"] is None: continue
        r=extract(row,path)
        if r is None: continue
        observer=1-r["color"]
        tokens=[]; altered=[]
        for ply,e in enumerate(row["moves"][:r["first_capture"]+3]):
            priv=e["capturer_only"] if ply%2==observer else ""
            tokens.append(e["public"]+priv)
            altered.append(e["public"]+("R" if priv else ""))
        got=state(tokens)
        if got is None: raise AssertionError(tokens)
        prefix,index,move,viewer,urn=got
        if list(prefix)!=r["visible"] or index!=r["first_capture"] or move!=r["action"] or viewer!=observer or urn!=r["urn"]:
            raise ValueError("runtime/extraction mismatch")
        if state(altered)!=got: raise ValueError("observer's private captures reached model")
        checked+=1
print(json.dumps({"eligible_replays_checked":checked,"deal_splits_checked":len(splits),"privacy_checks":"passed"}))
