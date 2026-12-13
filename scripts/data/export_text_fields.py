#!/usr/bin/env python3
from __future__ import annotations

import argparse

from vnm.io import read_jsonl, write_lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Export aligned source and reference line files from normalized JSONL.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--source-output", required=True)
    parser.add_argument("--reference-output", required=True)
    args = parser.parse_args()
    rows = read_jsonl(args.input)
    write_lines(args.source_output, [str(row.get("src_en", "")) for row in rows])
    write_lines(args.reference_output, [str(row.get("target", "")) for row in rows])
    print(f"[DONE] exported {len(rows)} aligned source/reference rows")


if __name__ == "__main__":
    main()
