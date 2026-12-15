"""Compare full hidden deals, including board symmetries, before or after an arena match."""
import argparse
from collections import Counter, defaultdict
from functools import cache
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "arena/referee"), str(ROOT / "research/external-data")]
from audit_mist import initial, transposed
from jieqi.setup import Setup, square
from selfplay.audit import START
from selfplay.records import CODES, POOL, games, native_deal_seed, shard_seed

HISTORICAL = (
    "model/diagnostics/quiet-policy-secondary-8k",
    "experiments/holdout-native-policy-50",
    "experiments/holdout-depth-50",
    "experiments/holdout-inference-50",
)
ANDROID_ENGINE = "d8fe404465f096f58087323e6a0182b509d321c5b9bc2df0709cba76c689d60d"


def read(path):
    return json.loads(path.read_bytes())


def json_lines(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as stream:
        for line in stream:
            yield json.loads(line)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pair_seed(master, pair):
    return int.from_bytes(hashlib.sha256(f"jieqi-pair-v1/{master}/{pair}".encode()).digest()[:8], "little")


@cache
def arena_board(seed):
    return Setup.from_seed(seed).truth_string()


def variants(board):
    mirror = "".join(board[start:start + 9][::-1] for start in range(0, 90, 9))
    return {"exact": board, "file_mirror": mirror, "rotate_swap_colors": board[::-1].swapcase(),
            "rotate_swap_colors_and_mirror": mirror[::-1].swapcase()}


def source_files():
    output = subprocess.check_output(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=ROOT)
    return sorted({ROOT / name for name in output.decode().split("\0") if name})


def check_moves(board, moves, fmt):
    # On the starting square an unrevealed token retains its identity until it moves or is taken.
    truth = list(board)
    hidden = [piece not in ".kK" for piece in truth]
    for event in moves:
        if fmt == "jqe":
            token = event["m"]
        elif fmt == "bandit":
            token = event[:4]
        else:
            token = event["public"][:4]
        src, dst = square(token[:2]), square(token[2:])
        mover, victim = truth[src], truth[dst]
        reveal, capture = mover if hidden[src] else "", victim if hidden[dst] else ""
        if fmt == "jqe":
            ok = (event["r"] == (reveal.upper() or None) and
                  event["c"] == (None if victim == "." else victim.upper()))
        elif fmt == "bandit":
            ok = event == token + reveal + ("/" + capture if capture else "")
        else:
            ok = event["public"] == token + reveal and event["capturer_only"] == capture
        if mover == "." or not ok:
            raise ValueError(f"{fmt} observation and generator disagree at {token}")
        hidden[src] = hidden[dst] = False
        truth[src], truth[dst] = ".", mover


def native_sources(paths):
    shards = [p for p in paths if p.match("selfplay/*/shards/shard-*/games.json")]
    if not shards:
        raise ValueError("No selfplay shards available")
    batches = []
    for p in shards:
        meta = read(p)
        cfg = read(p.parents[1] / "config.json")
        seed = int(meta["seed"])
        if (cfg["engine_sha256"] != ANDROID_ENGINE or cfg["random_plies"] != 0 or
                shard_seed(cfg["campaign"], meta["shard"]) != seed):
            raise ValueError(f"Unsupported native selfplay provenance in {p}")
        ids = [native_deal_seed(seed, i) for i in range(len(meta["games"]))]
        if [str(s) for s in ids] != [g["deal"] for g in meta["games"]]:
            raise ValueError(f"Native game seed provenance differs in {p}")
        batches.append((p.parent / "observations.bin.gz", meta, ids))
    probe = ROOT / "selfplay/diagnostics/initial-three-games.json"
    meta = read(probe)
    if meta["engine_sha256"] != ANDROID_ENGINE or meta["random_plies"] != 0:
        raise ValueError("Unsupported native probe generator")
    batches.append((probe.with_suffix(".bin.gz"), meta,
                    [native_deal_seed(int(meta["seed"]), i) for i in range(len(meta["plies"]))]))
    seed_input = "".join(f"{seed}\n" for _, _, ids in batches for seed in ids)
    with tempfile.TemporaryDirectory() as temp:
        helper = Path(temp) / "native-deal"
        subprocess.run(["c++", "-O2", "-std=c++17", str(ROOT / "research/layouts/native_deal.cpp"),
                        "-o", str(helper)], check=True)
        layouts = iter(subprocess.check_output([helper], input=seed_input, text=True).splitlines())

    for path, meta, ids in batches:
        data = gzip.decompress(path.read_bytes())
        if digest(data) != meta["raw_sha256"]:
            raise ValueError(f"Native observations hash mismatch in {path}")
        boards = set()
        for _, records in zip(ids, games(data), strict=True):
            bag = iter(next(layouts))
            board = "".join(next(bag) if p == 8 else next(bag).lower() if p == 24 else CODES[p & 15].lower()
                            if p & 16 else CODES[p] for p in START)
            if next(bag, None) is not None:
                raise ValueError("Incorrect native deal length")
            # Compare each recorded public board and the side-to-move private urn against the deal.
            public = bytearray(START)
            urns = [[[2, 2, 2, 2, 2, 5] for _ in range(2)] for _ in range(2)]
            for r in records:
                side, move = r[1], r[18]
                if public != r[0] or tuple(urns[side][0] + urns[side][1]) != r[2:14]:
                    raise ValueError(f"Native truth disagrees with observer in {path} at ply {r[17]}")
                src, dst = move & 127, move >> 7 & 127
                piece, other = public[src], 1 - side
                if public[dst] & 15 == 8:
                    urns[side][other][POOL.index(board[dst].upper())] -= 1
                if piece & 15 == 8:
                    kind = board[src].upper()
                    for observer in urns:
                        observer[side][POOL.index(kind)] -= 1
                    piece = CODES.index(kind) + 16 * side
                public[src], public[dst] = 0, piece
            boards.add(board)
        yield path, boards, len(ids)


def mist_source():
    folder = ROOT / "research/external-data/mist-jieqi"
    raw = gzip.decompress((folder / "games.json.gz").read_bytes())
    if digest(raw) != read(folder / "source.json")["original_sha256"]:
        raise ValueError("Mist source bytes differ")
    corpus = json.loads(raw)
    boards = {}
    for row in corpus["layouts"]:
        truth = initial(row["seed"])
        identity = digest(json.dumps(truth, separators=(",", ":")).encode())
        if identity != row["layoutSha256"]:
            raise ValueError("Historical Mist layout hash mismatch")
        boards[identity] = "".join("." if (piece := truth[transposed(s)]) is None else
                                   piece["type"] if piece["side"] == "r" else piece["type"].lower()
                                   for s in range(90))
    if set(boards) != {row["layoutSha256"] for row in corpus["games"]}:
        raise ValueError("Mist games and layout manifest differ")
    return set(boards.values()), len(corpus["games"])


def inventory():
    sets = defaultdict(set)
    counts = Counter()
    played_pairs = defaultdict(list)
    paths = source_files()
    files = defaultdict(list)
    for path in paths:
        rel = path.relative_to(ROOT).as_posix()
        folder = str(path.parent.relative_to(ROOT))
        if path.name == "games.jsonl":
            group = folder
            fmt = "arena"
            manifest = read(path.parent / "manifest.json")
        elif path.name == "games.jsonl.gz" and (rel.startswith("research/data/jqe-formal/")
                or rel.startswith("research/external-data/jqe-202610/")):
            group = "jqe_formal" if rel.startswith("research/data/") else "jqe_additional"
            fmt = "jqe"
        elif path.match("bandit/train/*.jsonl.gz"):
            group, fmt = "bandit_training", "bandit"
        else:
            continue
        files[group].append(rel)
        for row in json_lines(path):
            seed = int(row["seed"])
            if fmt == "arena":
                if seed != pair_seed(manifest["seed"], row["pair"]):
                    raise ValueError(f"Pair seed mismatch in {path}")
                played_pairs[group].append((row["pair"], row["red"], row["black"]))
            board = arena_board(seed)
            check_moves(board, row["moves"], fmt)
            sets[group].add(board)
            counts[group] += 1
        if fmt == "arena":
            # A registered but interrupted match can still reserve deals for later resumption.
            registered = {arena_board(pair_seed(manifest["seed"], i)) for i in range(manifest["pairs"])}
            pending = registered - sets[group]
            if pending:
                sets["reserved/" + group] = pending
                files["reserved/" + group].append(str((path.parent / "manifest.json").relative_to(ROOT)))
    for path, boards, n in native_sources(paths):
        group = str(path.relative_to(ROOT).parents[2]) if "shards" in path.parts else "selfplay/diagnostics"
        sets[group].update(boards)
        counts[group] += n
        files[group].append(str(path.relative_to(ROOT)))
    sets["mist"], counts["mist"] = mist_source()
    files["mist"].append("research/external-data/mist-jieqi/games.json.gz")
    for group in HISTORICAL:
        expected = {(i, red, black) for i in range(100)
                    for red, black in (("baseline", "candidate"), ("candidate", "baseline"))}
        if len(played_pairs[group]) != len(expected) or set(played_pairs[group]) != expected:
            raise ValueError(f"Historical color pairs incomplete in {group}")
    if not all(sets.get(key) for key in ("jqe_formal", "jqe_additional", "bandit_training",
                                          "selfplay/round1", "selfplay/round2", "mist")):
        raise ValueError("Missing reference group")
    return sets, counts, files


def compare(target, boards, sets):
    references = {name: values for name, values in sets.items() if name != target}
    # Compare the original 90-square strings. Hashes only commit to the report and identify collisions.
    reference = set().union(*references.values())
    matches = []
    seen = {}
    for i, board in enumerate(boards):
        for transform, alternative in variants(board).items():
            if alternative in reference:
                matches.append({"pair": i, "transform": transform, "layout_sha256": digest(board.encode()),
                                "sources": sorted(name for name, values in references.items() if alternative in values)})
            if alternative in seen:
                matches.append({"pair": i, "transform": transform, "other_target_pair": seen[alternative]})
        seen[board] = i
    return {"pairs": len(boards), "distinct_original_layouts": len(seen),
            "compared_distinct_reference_layouts": len(reference), "matches": matches,
            "ordered_layouts_sha256": digest("".join(boards).encode())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--seed", type=int, help="Proposed arena master seed")
    mode.add_argument("--freeze", type=Path, help="Check a frozen arena seed/pairs file before play")
    parser.add_argument("--pairs", type=int, default=100, help="Number of pairs with --seed")
    parser.add_argument("--out", type=Path, help="Write JSON to this path (default stdout)")
    args = parser.parse_args()
    if args.freeze:
        freeze = read(args.freeze)
        seed, n = freeze["seed"], freeze["pairs"]
    else:
        seed, n = args.seed, args.pairs
    if n < 1:
        parser.error("pair count must be positive")
    sets, counts, files = inventory()
    targets = HISTORICAL if seed is None else ("proposed",)
    result = {}
    for target in targets:
        if target != "proposed":
            cfg = read(ROOT / target / "manifest.json")
            seed, n = cfg["seed"], cfg["pairs"]
        boards = [arena_board(pair_seed(seed, i)) for i in range(n)]
        if target != "proposed" and sets[target] != set(boards):
            raise ValueError(f"Historical logs and registered deals disagree in {target}")
        result[target] = compare(target, boards, sets)
        result[target]["master_seed"] = seed
    report = {"targets": result, "sources": {name: {"distinct_layouts": len(values),
              "recorded_games": counts[name], "files": sorted(files[name])} for name, values in sorted(sets.items())},
              "scope": "Archived arena, bandit, native AB, external JQE and Mist complete games and deals. "
                       "Original third-party network training deals are unavailable. Standalone observer FENs, "
                       "features, policy histories and weights do not identify complete deals on their own."}
    output = json.dumps(report, indent=2) + "\n"
    if args.out:
        args.out.write_text(output)
    else:
        print(output, end="")
    return int(any(item["matches"] for item in result.values()))


if __name__ == "__main__":
    sys.exit(main())
