#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from vnm.gate import fit_thresholds
from vnm.io import read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit the global five-feature reliability gate on VG development data.")
    parser.add_argument("--inputs", nargs="+", required=True, help="Filtered fusion-retrieval JSONL files for all VG-dev languages")
    parser.add_argument("--output", required=True)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--tau", type=float, default=0.02)
    parser.add_argument("--strictness", type=float, default=0.20)
    args = parser.parse_args()

    rows = []
    for path in args.inputs:
        rows.extend(read_jsonl(path))
    result = fit_thresholds(rows, k=args.k, tau=args.tau, strictness=args.strictness)
    result["input_files"] = [Path(path).name for path in args.inputs]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[DONE] fitted global gate on {len(rows)} VG-dev records: {output}")


if __name__ == "__main__":
    main()
