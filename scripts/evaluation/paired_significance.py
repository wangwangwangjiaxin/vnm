#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from vnm.io import read_lines, require_equal_lengths


def corpus_score(metric: str, hypotheses: list[str], references: list[str]) -> float:
    import sacrebleu

    if metric == "bleu":
        return float(sacrebleu.corpus_bleu(hypotheses, [references]).score)
    if metric == "chrf":
        return float(sacrebleu.corpus_chrf(hypotheses, [references], beta=2, word_order=2, eps_smoothing=True).score)
    raise ValueError(metric)


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired approximate-randomization test for corpus BLEU or chrF++.")
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--system", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--metric", choices=["bleu", "chrf"], required=True)
    parser.add_argument("--trials", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    baseline = read_lines(args.baseline)
    system = read_lines(args.system)
    references = read_lines(args.reference)
    n = require_equal_lengths(baseline=baseline, system=system, reference=references)
    baseline_score = corpus_score(args.metric, baseline, references)
    system_score = corpus_score(args.metric, system, references)
    observed = system_score - baseline_score

    rng = random.Random(args.seed)
    exceed = 0
    for _ in range(args.trials):
        permuted_a = []
        permuted_b = []
        for a, b in zip(baseline, system):
            if rng.random() < 0.5:
                permuted_a.append(a)
                permuted_b.append(b)
            else:
                permuted_a.append(b)
                permuted_b.append(a)
        delta = corpus_score(args.metric, permuted_b, references) - corpus_score(args.metric, permuted_a, references)
        if abs(delta) >= abs(observed):
            exceed += 1
    p_value = (exceed + 1) / (args.trials + 1)
    result = {
        "metric": args.metric,
        "n": n,
        "baseline": baseline_score,
        "system": system_score,
        "delta": observed,
        "trials": args.trials,
        "seed": args.seed,
        "p_value_two_sided": p_value,
    }
    print(json.dumps(result, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
