"""Paired cold versus warmed node-limited diagnostics using the same binary and network."""
import json
import os
from pathlib import Path
from train import CACHE, DIR, EXE, NET, Engine, engine_spec


def run(warm, keys):
    if warm:
        os.environ["JIEQI_TT_SEED"] = str(CACHE/"opening.tt")
    else:
        os.environ.pop("JIEQI_TT_SEED", None)
    engine = Engine(engine_spec(EXE, ["EvalFile="+str(NET)]),16)
    rows = []
    try:
        for h in keys:
            engine.send("ucinewgame")
            if warm:
                info, _ = engine.wait("info string imported TT priors", 30)
                if int(info.split()[-1]) != json.loads((DIR/"training-result.json").read_text())["frozen"]:
                    raise ValueError(info)
            engine.send("isready")
            engine.wait("readyok", 30)
            m, d = engine.search(h.split(), "nodes 60000")
            rows.append({"prefix":h,"move":m,**d})
    finally:
        engine.close()
    return rows


if __name__ == "__main__":
    keys = ["", "a3a4R", "a3a4P", "c3c4C", "b0c2A", "a3a4P a6a5r"]
    result = {m:run(m=="warm", keys) for m in ("cold","warm")}
    print(json.dumps(result, indent=2))
