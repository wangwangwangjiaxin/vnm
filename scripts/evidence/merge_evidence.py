#!/usr/bin/env python3
from __future__ import annotations

import argparse

from vnm.io import read_jsonl, record_id, write_jsonl


def index_rows(path: str) -> dict[str, dict]:
    return {record_id(row, index): row for index, row in enumerate(read_jsonl(path))}


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge base records, text priors, fusion priors, and local keywords.")
    parser.add_argument("--base", required=True)
    parser.add_argument("--text-prior", required=True)
    parser.add_argument("--fusion-prior", required=True)
    parser.add_argument("--keywords", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    base = read_jsonl(args.base)
    text_map = index_rows(args.text_prior)
    fusion_map = index_rows(args.fusion_prior)
    keyword_map = index_rows(args.keywords)
    output = []
    for index, row in enumerate(base):
        key = record_id(row, index)
        if key not in text_map or key not in fusion_map or key not in keyword_map:
            raise KeyError(f"Missing evidence for record {key}")
        merged = dict(row)
        merged["text_strong_hints"] = text_map[key].get("prior", {}).get("strong_hints", "")
        merged["fusion_strong_hints"] = fusion_map[key].get("prior", {}).get("strong_hints", "")
        merged["local_keywords"] = keyword_map[key].get("local_keywords", [])
        merged["local_kw_hint_en"] = keyword_map[key].get("local_kw_hint_en", "")
        output.append(merged)
    write_jsonl(args.output, output)
    print(f"[DONE] merged {len(output)} records")


if __name__ == "__main__":
    main()
