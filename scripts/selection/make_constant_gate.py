#!/usr/bin/env python3
from __future__ import annotations

import argparse

from vnm.io import read_jsonl, record_id, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Create an all-on or all-off gate log for controlled ablations.")
    parser.add_argument("--input", required=True, help="Normalized source or retrieval JSONL")
    parser.add_argument("--state", choices=["on", "off"], required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = read_jsonl(args.input)
    gate_on = args.state == "on"
    logs = [{"id": record_id(row, i), "lang": row.get("lang"), "split": row.get("split"), "gate_on": gate_on, "gate_reason": f"constant_{args.state}"} for i, row in enumerate(rows)]
    write_jsonl(args.output, logs)
    print(f"[DONE] wrote {len(logs)} constant-{args.state} decisions")


if __name__ == "__main__":
    main()
