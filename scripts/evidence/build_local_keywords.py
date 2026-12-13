#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import string

from vnm.io import read_jsonl, write_jsonl

STOPWORDS = {
    "a", "an", "the", "of", "to", "in", "on", "at", "for", "with", "and", "or", "as", "is", "are",
    "was", "were", "this", "that", "these", "those", "it", "its", "there", "here", "into", "over", "under",
}
IRREGULAR = {"men": "man", "women": "woman", "children": "child", "people": "person", "mice": "mouse"}


def tokens(text: str) -> list[str]:
    values = re.findall(r"[A-Za-z]+", str(text or "").lower())
    output = []
    for value in values:
        if value in STOPWORDS:
            continue
        if value in IRREGULAR:
            value = IRREGULAR[value]
        elif value.endswith("ies") and len(value) > 4:
            value = value[:-3] + "y"
        elif value.endswith("s") and not value.endswith("ss") and len(value) > 3:
            value = value[:-1]
        output.append(value)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deterministic local visual keyword hints.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-keywords", type=int, default=10)
    parser.add_argument("--min-overlap", type=int, default=2)
    args = parser.parse_args()

    rows = read_jsonl(args.input)
    for row in rows:
        source = tokens(str(row.get("src_en", "")))
        description = tokens(str(row.get("image_description_en", "")))
        source_set = set(source)
        overlap = [token for token in description if token in source_set]
        selected = list(dict.fromkeys(overlap))
        if len(selected) < args.min_overlap:
            selected.extend(token for token in description if token not in selected)
        if not selected:
            selected.extend(source)
        selected = list(dict.fromkeys(selected))[: args.max_keywords]
        row["local_keywords"] = selected
        row["local_kw_hint_en"] = "Visual keywords (for disambiguation only): " + ", ".join(selected) if selected else ""
    write_jsonl(args.output, rows)
    print(f"[DONE] wrote {len(rows)} records to {args.output}")


if __name__ == "__main__":
    main()
