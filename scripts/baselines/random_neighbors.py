#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random

from vnm.io import read_jsonl, write_jsonl
from vnm.retrieval import filter_and_refill


def main() -> None:
    parser = argparse.ArgumentParser(description="Random-neighbor control with the same leakage filter and final evidence budget.")
    parser.add_argument("--queries", required=True)
    parser.add_argument("--memory", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--pool-size", type=int, default=200)
    parser.add_argument("--final-k", type=int, default=4)
    parser.add_argument("--duplicate-threshold", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    queries = read_jsonl(args.queries)
    memory = read_jsonl(args.memory)
    rng = random.Random(args.seed)
    output = []
    for query in queries:
        order = list(range(len(memory)))
        rng.shuffle(order)
        sampled = []
        for index in order[: min(args.pool_size, len(order))]:
            record = memory[index]
            sampled.append({
                "id": record.get("id"),
                "image_id": record.get("image_id", record.get("image")),
                "en_text": record.get("src_en", ""),
                "target": record.get("target", ""),
                "score": 0.0,
            })
        kept, counts = filter_and_refill(query, sampled, args.final_k, args.duplicate_threshold)
        row = dict(query)
        row.update({"retrieval_mode": "random", "retrieved": kept, "anti_leakage": counts, "seed": args.seed})
        output.append(row)
    write_jsonl(args.output, output)
    print(f"[DONE] wrote {len(output)} random-control retrieval rows")


if __name__ == "__main__":
    main()
