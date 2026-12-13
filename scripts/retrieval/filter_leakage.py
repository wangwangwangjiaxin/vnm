#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter

from vnm.io import read_jsonl, write_jsonl
from vnm.retrieval import filter_and_refill


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply same-image, identical-caption, and near-duplicate filtering.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--final-k", type=int, default=4)
    parser.add_argument("--duplicate-threshold", type=float, default=0.85)
    args = parser.parse_args()

    rows = read_jsonl(args.input)
    totals: Counter[str] = Counter()
    incomplete = 0
    for row in rows:
        kept, counts = filter_and_refill(row, row.get("retrieved", []), args.final_k, args.duplicate_threshold)
        row["retrieved"] = kept
        row["anti_leakage"] = counts
        totals.update(counts)
        if len(kept) < args.final_k:
            incomplete += 1
    write_jsonl(args.output, rows)
    print(f"[DONE] rows={len(rows)} incomplete={incomplete} removed={dict(totals)}")


if __name__ == "__main__":
    main()
