"""Run the unchanged arena and record an extra field from the already-emitted UCI output."""
from pathlib import Path
import sys
import json
import secrets

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"arena"))
import match


class ObservedEngine(match.Engine):
    def _read(self):
        for line in self.proc.stdout:
            line = line.rstrip()
            if line.startswith("info string inferred root weights "):
                values = list(map(int,line.split()[5:]))
                if len(values) != 6:
                    raise ValueError("invalid root distribution in engine output")
                self.root_weights = values
            self.lines.put(line)
        self.lines.put(None)

    def search(self, history, go):
        self.root_weights = None
        move, detail = super().search(history,go)
        if self.root_weights is not None:
            detail["inferred_root_weights"] = self.root_weights
        return move,detail


def confirmation_seed(path):
    if path.exists():
        return json.loads(path.read_text())["seed"]
    # Validate non-reuse against saved run metadata. No outcomes enter the seed selection.
    used=set()
    for manifest in ROOT.rglob("manifest.json"):
        if ".cache" in manifest.parts or ".git" in manifest.parts:
            continue
        try:
            used.add(str(json.loads(manifest.read_text()).get("seed","")))
        except (ValueError,OSError):
            pass
    while True:
        seed=secrets.randbits(63)
        if str(seed) not in used:
            break
    data=dict(seed=seed,pairs=32,go="movetime 50",threads=1,jobs=1,hash_mb=16,
              qualification="development confirmation, no candidate changes after 14/24 pilot",
              completion_gate="start after experiments/holdout-depth-50/summary.json exists")
    with path.open("x") as f: f.write(json.dumps(data,indent=2)+"\n")
    return seed


if __name__=="__main__":
    out=ROOT/"inference/confirm-50"
    out.mkdir(parents=True,exist_ok=True)
    seed=confirmation_seed(out/"design.json")
    if "--freeze" in sys.argv:
        print(seed)
    else:
        if not (ROOT/"experiments/holdout-depth-50/summary.json").is_file():
            raise RuntimeError("waiting for managed compute slot")
        sys.argv=[sys.argv[0],"--candidate",str(ROOT/"inference/engine"),
                  "--baseline",str(ROOT/".cache/AB-JChess-20261127/abjchess-android-x86_64"),
                  "--movetime","50","--pairs","32","--seed",str(seed),"--jobs","1","--hash","16","--out",str(out)]
        match.Engine=ObservedEngine
        sys.exit(match.main())
