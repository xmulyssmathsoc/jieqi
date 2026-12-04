"""Compare mixed-pool static inference with the probability-weighted point-pool network."""
import argparse
import json
from pathlib import Path
from statistics import mean
from verify import eval_positions

BOARDS = (
    "3ak4/4a4/9/9/9/9/X8/9/9/3RK4",
    "3ak4/4a4/9/9/9/9/8X/9/9/3RK4",
    "2bak4/3ra4/9/9/9/9/4X4/9/9/2RBK4",
    "2bak4/4a4/9/9/9/9/9/1X7/9/2RCK4",
)
POOLS = ({"P": 5, "R": 1}, {"N": 1, "C": 1}, {"R": 2, "C": 2, "P": 1},
         {"B": 2, "P": 2, "A": 2}, {"R": 1, "N": 1, "C": 1, "P": 1})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "baseline", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    result = []
    for board in BOARDS:
        pool_strings = ["".join(k + str(v) for k, v in pool.items()) for pool in POOLS]
        types = sorted({t for pool in POOLS for t in pool})
        all_positions = [(board, pool) for pool in pool_strings + types]
        original = eval_positions(args.baseline.resolve(), all_positions)
        candidate = eval_positions(args.candidate.resolve(), all_positions)
        conditional = dict(zip(types, original[len(POOLS):]))
        for i, pool in enumerate(POOLS):
            expected = sum(conditional[k] * v for k, v in pool.items()) / sum(pool.values())
            result.append(dict(board=board, pool=pool_strings[i], official=original[i],
                               posterior=candidate[i], weighted_static_cp=expected))
    stats = {key: mean(abs(r[key] - r['weighted_static_cp']) for r in result) for key in ('official', 'posterior')}
    args.out.write_text(json.dumps(dict(mean_abs_deviation_cp=stats, positions=result), indent=2)+'\n')


if __name__ == "__main__":
    main()
