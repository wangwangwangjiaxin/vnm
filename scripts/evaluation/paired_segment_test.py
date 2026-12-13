#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired sign-flip permutation test for COMET/XCOMET segment scores.")
    parser.add_argument("--baseline-json", required=True)
    parser.add_argument("--system-json", required=True)
    parser.add_argument("--score-key", required=True, help="e.g. COMET_segment_scores")
    parser.add_argument("--trials", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    baseline = json.loads(Path(args.baseline_json).read_text(encoding="utf-8"))[args.score_key]
    system = json.loads(Path(args.system_json).read_text(encoding="utf-8"))[args.score_key]
    if len(baseline) != len(system):
        raise ValueError("Segment score arrays are not aligned")
    differences = [float(b) - float(a) for a, b in zip(baseline, system)]
    observed = sum(differences) / max(1, len(differences))
    rng = random.Random(args.seed)
    exceed = 0
    for _ in range(args.trials):
        permuted = sum(value if rng.random() < 0.5 else -value for value in differences) / max(1, len(differences))
        if abs(permuted) >= abs(observed):
            exceed += 1
    result = {
        "score_key": args.score_key,
        "n": len(differences),
        "mean_delta": observed,
        "trials": args.trials,
        "seed": args.seed,
        "p_value_two_sided": (exceed + 1) / (args.trials + 1),
    }
    print(json.dumps(result, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
