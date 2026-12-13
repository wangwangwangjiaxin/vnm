#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter

from vnm.io import read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize gate decisions and COMET-QE candidate choices.")
    parser.add_argument("--gate-log", required=True)
    parser.add_argument("--selection-detail", default="")
    args = parser.parse_args()

    gates = read_jsonl(args.gate_log)
    n = len(gates)
    on = sum(bool(row.get("gate_on")) for row in gates)
    summary = {
        "n": n,
        "gate_on": on,
        "gate_off": n - on,
        "gate_on_ratio": on / max(1, n),
        "reasons": dict(Counter(str(row.get("gate_reason", "unknown")) for row in gates)),
    }
    if args.selection_detail:
        selections = read_jsonl(args.selection_detail)
        if len(selections) != n:
            raise ValueError("Gate and selection files are not aligned")
        summary["picked"] = dict(Counter(str(row.get("picked", "unknown")) for row in selections))
        summary["mean_candidate_pool_size"] = sum(len(row.get("candidate_pool", [])) for row in selections) / max(1, n)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
