"""Build a synthetic opening tree by modelling both seats and sampling no deals."""
import argparse
from collections import Counter
import heapq
import json
from pathlib import Path

from book.policy import MAX_PLY, canonical, reflect
from oracle.generate import Teacher, dark_and_urn, successors


def public_children(history, move):
    """Exact marginal probabilities of public reveals, up to the first private capture."""
    dark, _ = dark_and_urn(history)
    if move[2:4] in dark:
        return []
    children = successors(history, move)
    total = sum(n for n, _ in children)
    return [(n / total, canonical(h.split())[0]) for n, h in children]


def load_records(path, id_field):
    if not path.exists():
        return {}
    with path.open() as stream:
        return {row[id_field]: row for row in map(json.loads, stream)}


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "config.json"
    import hashlib
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest()
              for name, path in (("teacher", args.teacher), ("teacher_net", args.teacher_net),
                                 ("baseline", args.baseline), ("baseline_net", args.baseline_net))}
    config = {"schema": 1, "sha256": hashes, "depth": args.depth, "teacher_nodes": args.nodes,
              "reply_nodes": args.reply_nodes}
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("output belongs to a different configuration")
    manifest.write_text(json.dumps(config, indent=2) + "\n")
    label_path = args.output / "opening.jsonl"
    reply_path = args.output / "response-model.jsonl"
    labels = load_records(label_path, "history")
    replies = load_records(reply_path, "history")
    if len(labels) >= args.labels:
        return
    engine = Teacher(args.teacher, args.teacher_net)
    baseline = Teacher(args.baseline, args.baseline_net)

    def save(record, data, file):
        data[record["history"]] = record
        file.write(json.dumps(record, separators=(",", ":")) + "\n")
        file.flush()

    def label(history, file):
        if history not in labels:
            plies = len(history.split())
            nodes = args.nodes * (4 if plies < 2 else 2 if plies < 4 else 1)
            pick = engine.search(history, nodes)
            save({"history": history, "bestmove": pick["move"], "search": pick}, labels, file)
        return labels[history]["bestmove"]

    def predict(history, file):
        if history not in replies:
            predictions = []
            mirror = " ".join(map(reflect, history.split()))
            for nodes in args.reply_nodes:
                # Baseline move ordering can prefer one wing; model both orientations.
                for prefix, flipped in ((history, False), (mirror, True)):
                    pick = baseline.search(prefix, nodes)
                    mv = reflect(pick["move"]) if flipped else pick["move"]
                    predictions.append(dict(canonical_move=mv, reflected=flipped, search=pick))
            save({"history": history, "predictions": predictions}, replies, file)
        return Counter(row["canonical_move"] for row in replies[history]["predictions"])

    # Half of the modelled trajectories start from each colour. Every canonical
    # history has one canonical parent. Combine equivalent outcomes before queueing.
    queue = [(-0.5, "", True), (-0.5, "", False)]
    try:
        with label_path.open("a") as lf, reply_path.open("a") as rf:
            while queue and len(labels) < args.labels:
                neg_mass, history, our_turn = heapq.heappop(queue)
                if our_turn:
                    dist = {label(history, lf): 1}
                else:
                    dist = predict(history, rf)
                if len(history.split()) >= args.depth:
                    continue
                observations = Counter()
                for move, votes in dist.items():
                    for probability, child in public_children(history, move):
                        observations[child] += probability * votes / sum(dist.values())
                for child, prob in observations.items():
                    heapq.heappush(queue, (neg_mass * prob, child, not our_turn))
    finally:
        for model in (engine, baseline):
            model.process.terminate()
            model.process.wait()
    print(f"{len(labels)} candidate histories, {len(replies)} baseline predictions", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for flag in ("teacher", "teacher-net", "baseline", "baseline-net", "output"):
        ap.add_argument("--" + flag, type=Path, required=True)
    ap.add_argument("--labels", type=int, default=1000)
    ap.add_argument("--nodes", type=int, default=400000)
    ap.add_argument("--reply-nodes", nargs="+", type=int, default=[40000, 120000])
    ap.add_argument("--depth", type=int, choices=range(1, MAX_PLY + 1), default=MAX_PLY)
    run(ap.parse_args())
