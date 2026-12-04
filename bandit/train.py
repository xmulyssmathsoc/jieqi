"""Learn red and black opening responses from terminal, common-random-number game rollouts."""
from collections import Counter, defaultdict
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "arena")]
from book.policy import canonical, reflect
from match import Color, Engine, GameStatus, LIB, NativeGame, NativeRules, Setup, apply, engine_spec, sha

OUT = ROOT / "bandit/train"
CANDIDATE = ROOT / ".cache/native-abj-policy/bin/abjchess-x86-64-avx512icl"
BASELINE = ROOT / ".cache/AB-JChess-20261127/abjchess-android-x86_64"
NET = BASELINE.with_name("abjchess-20261127.nnue")
RED = ["auto", "a3a4", "c3c4", "e3e4", "b2b9", "b0c2", "c0e2", "b2e2", "b2b6"]
BLACK = ["auto", "a6a5", "i6i5", "c6c5", "e6e5", "c9a7", "b9c7", "b7b0", "g6g5"]


def seed(stage, deal):
    return int.from_bytes(hashlib.sha256(f"jieqi-outcome-bandit-v1/{stage}/{deal}".encode()).digest()[:8], "little")


def game(rules, engines, stage, deal, color, arm, budget):
    turn_of = {color: engines[0], color.opponent: engines[1]}
    true = list(Setup.from_seed(seed(stage, deal)).board)
    board = "".join(p.code() if p else "." for p in true)
    hist = {s: [] for s in Color}
    moves = []
    context, actual = "", ""
    for eng in engines:
        eng.send("ucinewgame")
        eng.send("isready")
        eng.wait("readyok", 45)
    with NativeGame(rules, board, Color.RED) as native:
        while len(moves) < 1000:
            s = native.snapshot()
            if s.status is not GameStatus.ONGOING:
                if s.status is GameStatus.DRAW:
                    reward = 0
                else:
                    wins = Color.RED if s.status is GameStatus.BLACK_LOSES else Color.BLACK
                    reward = int(wins is color)
                return dict(stage=stage, deal=deal, seed=str(seed(stage, deal)), color=color.value, arm=arm,
                            context=context, actual=actual, reward=reward, result=s.status.name, moves=moves)
            side = s.turn
            force = None
            opening = side is color and len(moves) < 2
            if opening:
                context, mirrored = canonical(hist[side])
                if arm != "auto":
                    force = reflect(arm) if mirrored else arm
                    if force not in rules.legal_moves(s.board, side):
                        force = None
            if force:
                mv = force
            else:
                go = "movetime 50" if len(moves) < 2 else f"nodes {budget}"
                mv, _ = turn_of[side].search(hist[side], go)
            if opening:
                actual = mv
            public, private = apply(true, native, hist, mv, side)
            moves.append(public + ("/" + private if private else ""))
    raise RuntimeError("no terminal in 1000 plies")


def read(stage):
    rows = []
    for p in sorted(OUT.glob(f"{stage}-*.jsonl.gz")):
        with gzip.open(p, "rt") as f:
            rows.extend(json.loads(l) for l in f)
    return rows


def rank(rows, side, context=None):
    by = defaultdict(dict)
    for r in rows:
        if r["color"] == side and (context is None or r["context"] == context):
            by[r["arm"]][(r["stage"], r["deal"])] = r["reward"]
    base = by["auto"]
    out = []
    for arm, ys in by.items():
        keys = sorted(base.keys() & ys.keys())
        if not keys:
            continue
        net = sum(ys[k] - base[k] for k in keys)
        # Six virtual paired ties regularize estimates from rare first-reveal states.
        out.append(dict(arm=arm, n=len(keys), wins=sum(ys[k] for k in keys), delta=net,
                        advantage=net / (len(keys) + 6)))
    return sorted(out, key=lambda x: (-x["advantage"], x["arm"] != "auto", x["arm"]))


def for_confirmation(rows, color):
    arms = {x["arm"] for x in rank(rows, color)[:3]} | {"auto"}
    if color == "black":
        for ctx in {r["context"] for r in rows if r["color"] == color}:
            estimates = rank(rows, color, ctx)
            if estimates and estimates[0]["n"] >= 4 and estimates[0]["delta"] >= 2:
                arms.add(estimates[0]["arm"])
    return sorted(arms)


def final(screen, confirmation):
    chosen, details = [], []
    for color in ("red", "black"):
        contexts = [""] if color == "red" else sorted({r["context"] for r in confirmation if r["color"] == color})
        global_scores = {s["arm"]: s for s in rank(confirmation, color)}
        for ctx in contexts:
            def stats(records):
                return {x["arm"]: x for x in rank(records, color, ctx)}
            prior = stats(screen)
            secondary = stats(confirmation)
            scores = {}
            for arm, obs in secondary.items():
                if arm == "auto" or obs["n"] < 3:
                    continue
                # Require a positive effect on the independent, higher-node confirmation games.
                if obs["delta"] <= 0:
                    continue
                p = prior.get(arm, {})
                shrunk = (obs["delta"] + 0.35*p.get("delta", 0) + 4*global_scores[arm]["advantage"]) / (
                    obs["n"] + 0.35*p.get("n", 0) + 8)
                if shrunk >= 0.025:
                    scores[arm] = shrunk
            arm = max(scores, key=scores.get) if scores else None
            if arm:
                chosen.append({"history": ctx, "bestmove": arm})
            details.append(dict(color=color, context=ctx, screen=prior, confirmation=secondary, scores=scores,
                                chosen=arm))
    return chosen, details


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    spec = [engine_spec(p, ["EvalFile=" + str(NET)]) for p in (CANDIDATE, BASELINE)]
    manifest = dict(engines=spec, referee=sha(LIB), script=sha(__file__), budget={"screen":1024, "confirm":3072},
                    seeds="first 8 SHA256 bytes little endian of jieqi-outcome-bandit-v1/STAGE/DEAL",
                    red_arms=RED, black_arms=BLACK, clock_first_two_plies_ms=50, hash_mb=16, threads=1,
                    screen_deals=24, confirmation_deals=48, payoff="terminal outright win; draw/loss=0")
    mf=OUT/"manifest.json"
    if mf.exists() and json.loads(mf.read_text()) != manifest:
        raise RuntimeError("incompatible manifest; need a new experiment")
    mf.write_text(json.dumps(manifest, indent=2)+"\n")
    rules = NativeRules(LIB)
    with ExitStack() as stack:
        engines = []
        for spec_i in spec:
            e = Engine(spec_i, 16)
            stack.callback(e.close)
            engines.append(e)
        for stage, deals, nodes in (("screen", 24, 1024), ("confirm", 48, 3072)):
            if stage == "screen":
                arms = {Color.RED: RED, Color.BLACK: BLACK}
            else:
                screen = read("screen")
                arms = {c: for_confirmation(screen, c.value) for c in Color}
                print("confirmation arms", arms, flush=True)
            for deal in range(deals):
                target = OUT / f"{stage}-{deal:03d}.jsonl.gz"
                if target.exists():
                    continue
                tmp = target.with_suffix(".part")
                with gzip.open(tmp, "wt", compresslevel=4) as f:
                    for c in Color:
                        for a in arms[c]:
                            row = game(rules, engines, stage, deal, c, a, nodes)
                            f.write(json.dumps(row, separators=(",", ":"))+"\n")
                tmp.replace(target)
                print(stage, deal+1, "/", deals, "deals", flush=True)
    screen, confirm = read("screen"), read("confirm")
    chosen, details = final(screen, confirm)
    (OUT/"estimates.json").write_text(json.dumps(details, indent=2)+"\n")
    (OUT.parent/"policy.jsonl").write_text("".join(json.dumps(x)+"\n" for x in chosen))
    print("fitted", chosen, flush=True)


if __name__ == "__main__":
    run()
