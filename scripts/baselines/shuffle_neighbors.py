#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random

from vnm.io import read_jsonl, write_jsonl
from vnm.retrieval import filter_and_refill


def main() -> None:
    parser = argparse.ArgumentParser(description="Shuffle-control retrieval preserving retrieved-list score distributions.")
    parser.add_argument("--input", required=True, help="A real retrieval JSONL")
    parser.add_argument("--output", required=True)
    parser.add_argument("--final-k", type=int, default=4)
    parser.add_argument("--duplicate-threshold", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = read_jsonl(args.input)
    order = list(range(len(rows)))
    random.Random(args.seed).shuffle(order)
    if len(rows) > 1 and all(index == shuffled for index, shuffled in enumerate(order)):
        order = order[1:] + order[:1]
    output = []
    for query_index, query in enumerate(rows):
        donor = rows[order[query_index]]
        kept, counts = filter_and_refill(query, donor.get("retrieved", []), args.final_k, args.duplicate_threshold)
        row = dict(query)
        row.update({"retrieval_mode": "shuffle", "retrieved": kept, "anti_leakage": counts, "seed": args.seed})
        output.append(row)
    write_jsonl(args.output, output)
    print(f"[DONE] wrote {len(output)} shuffled-control retrieval rows")


if __name__ == "__main__":
    main()
