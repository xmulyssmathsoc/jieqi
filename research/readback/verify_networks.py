"""Restore the published split NNUE archives and play a legal move with each."""
import hashlib
import json
import lzma
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from arena import match


def restore_and_check(path, expected, backend, model_file):
    compressed = b"".join(Path(str(path) + tail).read_bytes() for tail in (".part1", ".part2"))
    model = lzma.decompress(compressed)
    digest = hashlib.sha256(model).hexdigest()
    if digest != expected:
        raise ValueError(f"Weight mismatch for {path}")
    model_file.write_bytes(model)
    engine = match.Engine(match.engine_spec(backend, [f"EvalFile={model_file}"]), 16)
    try:
        move, timing = engine.search([], "nodes 5000")
    finally:
        engine.close()
    truth = list(match.Setup.from_seed(1).board)
    initial = "".join(piece.code() if piece else "." for piece in truth)
    with match.NativeGame(match.NativeRules(match.LIB), initial, match.Color.RED) as board:
        match.apply(truth, board, {color: [] for color in match.Color}, move, match.Color.RED)
    print(f"{path.relative_to(ROOT)} {digest} legal={move} nodes={timing['nodes']}")


def main():
    official = json.loads((ROOT / "opponent/release.json").read_text())
    backend = ROOT / ".cache" / official["release"] / "abjchess-android-x86_64"
    selfplay = json.loads((ROOT / "selfplay/round1/model/restore-check.json").read_text())
    expert = json.loads((ROOT / "experiments/dev-expert-head-50/manifest.json").read_text())
    depth = json.loads((ROOT / "experiments/holdout-depth-50/freeze.json").read_text())
    inputs = {
        "artifacts/selfplay-round1/round1.nnue.xz": selfplay["restored_sha256"],
        "challengers/compression/weights/expert-head-768.nnue.xz": expert["candidate"]["sha256"]["EvalFile"],
        "artifacts/depth-768/student.nnue.xz": depth["candidate"]["EvalFile"],
    }
    with tempfile.TemporaryDirectory() as folder:
        for name, expected in inputs.items():
            restore_and_check(ROOT / name, expected, backend, Path(folder) / "candidate.nnue")


if __name__ == "__main__":
    main()
