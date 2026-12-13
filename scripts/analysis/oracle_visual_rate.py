#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from vnm.io import read_lines, require_equal_lengths


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute the analysis-only chrF oracle visual preference rate.")
    parser.add_argument("--text", required=True)
    parser.add_argument("--visual", required=True)
    parser.add_argument("--reference", required=True)
    args = parser.parse_args()

    import sacrebleu

    text = read_lines(args.text)
    visual = read_lines(args.visual)
    reference = read_lines(args.reference)
    n = require_equal_lengths(text=text, visual=visual, reference=reference)
    visual_wins = 0
    for a, b, ref in zip(text, visual, reference):
        score_a = sacrebleu.sentence_chrf(a, [ref], beta=2, word_order=2, eps_smoothing=True).score
        score_b = sacrebleu.sentence_chrf(b, [ref], beta=2, word_order=2, eps_smoothing=True).score
        visual_wins += int(score_b > score_a)
    print(json.dumps({"n": n, "visual_wins": visual_wins, "oracle_visual_rate": visual_wins / max(1, n)}, indent=2))


if __name__ == "__main__":
    main()
