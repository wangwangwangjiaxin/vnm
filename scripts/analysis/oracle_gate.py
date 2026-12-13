#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from vnm.io import read_lines, require_equal_lengths, write_lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Construct the analysis-only chrF oracle between gate-on and gate-off pools.")
    parser.add_argument("--gate-on", required=True)
    parser.add_argument("--gate-off", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    import sacrebleu

    gate_on = read_lines(args.gate_on)
    gate_off = read_lines(args.gate_off)
    reference = read_lines(args.reference)
    n = require_equal_lengths(gate_on=gate_on, gate_off=gate_off, reference=reference)
    output = []
    off_wins = 0
    for on, off, ref in zip(gate_on, gate_off, reference):
        score_on = sacrebleu.sentence_chrf(on, [ref], beta=2, word_order=2, eps_smoothing=True).score
        score_off = sacrebleu.sentence_chrf(off, [ref], beta=2, word_order=2, eps_smoothing=True).score
        choose_off = score_off > score_on
        off_wins += int(choose_off)
        output.append(off if choose_off else on)
    write_lines(args.output, output)
    print(json.dumps({"n": n, "oracle_gate_off_wins": off_wins, "rate": off_wins / max(1, n)}, indent=2))


if __name__ == "__main__":
    main()
