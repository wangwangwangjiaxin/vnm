#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from vnm.gate import compute_features, decide
from vnm.io import read_jsonl, record_id, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply fixed VG-dev reliability thresholds to any evaluation set.")
    parser.add_argument("--input", required=True, help="Filtered fusion-retrieval JSONL")
    parser.add_argument("--thresholds", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    configuration = json.loads(Path(args.thresholds).read_text(encoding="utf-8"))
    k = int(configuration["k"])
    tau = float(configuration["tau"])
    thresholds = configuration["thresholds"]
    rows = read_jsonl(args.input)
    logs = []
    reasons: Counter[str] = Counter()
    for index, row in enumerate(rows):
        features = compute_features(row, k=k, tau=tau)
        gate_on, reason, margin = decide(features, thresholds)
        reasons[reason] += 1
        logs.append({
            "id": record_id(row, index),
            "lang": row.get("lang"),
            "split": row.get("split"),
            "gate_on": gate_on,
            "gate_reason": reason,
            "gate_margin": margin,
            "features": features,
            "thresholds": thresholds,
        })
    write_jsonl(args.output, logs)
    on = sum(bool(row["gate_on"]) for row in logs)
    print(f"[DONE] gate_on={on}/{len(logs)} ({100.0 * on / max(1, len(logs)):.2f}%) reasons={dict(reasons)}")


if __name__ == "__main__":
    main()
