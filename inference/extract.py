"""First private capture by official AB; extract only public statements up to its next choice."""
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "inference"
KINDS = "RNBACP"
COUNTS = (2, 2, 2, 2, 2, 5)
DARK = {f+r for f in "abcdfghi" for r in "09"} | {f+r for f in "bh" for r in "27"} | {f+r for f in "acegi" for r in "36"}


def extract(row, name):
    dark = DARK.copy()
    public = []
    uncaptured = [list(COUNTS), list(COUNTS)]
    hidden_index = None
    label = None
    actor = 0 if row["red"] == "baseline" else 1
    for i, ev in enumerate(row["moves"]):
        side = i % 2
        t = ev["public"]
        if side == actor and hidden_index is not None and i >= hidden_index + 2:
            # One prediction per game, immediately before observer's next turn.
            # Observer's own reveals up to this decision update the exact urn prior.
            counts = uncaptured[1-actor]
            if counts[KINDS.index(label)] == 0:
                raise ValueError("inconsistent first-capture label")
            if sum(n>0 for n in counts) <= 1:
                return None
            h = hashlib.sha256(f"opponent-action-split/{row['seed']}".encode()).digest()
            return {"source":name, "pair":row["pair"], "seed":row["seed"], "color":actor, "split":"test" if h[0]<64 else "train",
                    "visible":public, "first_capture":hidden_index, "action":t[:4], "urn":counts, "label":label}
        target, origin = t[2:4], t[:2]
        if target in dark and side == actor and hidden_index is None:
            hidden_index = i
            label = ev["capturer_only"].upper()  # supervision only
        if origin in dark:
            uncaptured[side][KINDS.index(t[4].upper())] -= 1
        dark.discard(origin)
        dark.discard(target)
        public.append(t)
    return None


def datasets():
    # Explicit development-only paths. Both engines and their roles are confirmed by the manifests.
    dirs = list((ROOT/"experiments").glob("dev-*")) + list((ROOT/"native").glob("dev-*"))
    dirs += list((ROOT/"belief").glob("*-ms50-s*")) + [ROOT/"calibration/dev-50",ROOT/"warmstart/dev-50"]
    return sorted(d for d in dirs if (d/"games.jsonl").exists() and (d/"manifest.json").exists())


def main():
    files, dedup, rows, games, rejection = {}, set(), [], 0, Counter()
    old = OUT/"dataset.json"
    locked = json.loads(old.read_text())["sources"] if old.exists() else {}
    paths = [ROOT/p for p in sorted(locked)] if locked else datasets()
    for d in paths:
        m = json.loads((d/"manifest.json").read_text())
        if m["baseline"]["sha256"]["engine"] != "d8fe404465f096f58087323e6a0182b509d321c5b9bc2df0709cba76c689d60d":
            continue
        raw=(d/"games.jsonl").read_bytes()
        source = str(d.relative_to(ROOT))
        if source in locked:
            spec = locked[source]
            want = spec["sha256"] if isinstance(spec,dict) else spec
            if isinstance(spec,dict):
                raw = raw[:spec["bytes"]]
            # Source development logs may have acquired further completed games after this extraction.
            if hashlib.sha256(raw).hexdigest() != want:
                digest, offset = hashlib.sha256(), 0
                for chunk in raw.splitlines(keepends=True):
                    digest.update(chunk)
                    offset += len(chunk)
                    if digest.hexdigest() == want:
                        raw = raw[:offset]
                        break
                else:
                    raise ValueError("could not reconstruct the pinned log prefix: "+source)
        files[source] = {"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest()}
        for line in raw.splitlines():
            g = json.loads(line)
            if g["result"] is None:
                continue
            games += 1
            r = extract(g, str(d.relative_to(ROOT)))
            if r is None:
                rejection["no eligible capture followed by an action"]+=1
                continue
            # Many development benchmarks intentionally replay the same shuffled deal. One identical
            # action/hypothesis test on that deal receives one vote regardless of the number of reruns.
            k = (r["seed"],r["color"],tuple(r["visible"]),r["first_capture"],r["action"])
            if k in dedup:
                rejection["duplicate on same deal"]+=1
                continue
            dedup.add(k)
            rows.append(r)
    with (OUT/"events.jsonl").open("w") as f:
        for i,r in enumerate(rows):
            f.write(json.dumps(dict(id=i,**r),separators=(",",":"))+"\n")
    meta={"engine":"AB-JChess-20261127 published x86_64", "complete_games":games, "unique_events":len(rows),
          "unique_deals":len({r["seed"] for r in rows}), "splits":dict(Counter(r["split"] for r in rows)),
          "excluded":dict(rejection),"sources":files}
    (OUT/"dataset.json").write_text(json.dumps(meta,indent=2)+"\n")
    print({k:v for k,v in meta.items() if k!="sources"})


if __name__=="__main__":
    main()
