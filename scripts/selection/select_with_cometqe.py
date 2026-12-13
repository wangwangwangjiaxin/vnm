#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from vnm.io import read_jsonl, read_lines, require_equal_lengths, write_jsonl, write_lines, record_id
from vnm.qe import load_model, score


def main() -> None:
    parser = argparse.ArgumentParser(description="COMET-QE selection with reliability-controlled text fallback.")
    parser.add_argument("--source-jsonl", required=True)
    parser.add_argument("--gate-log", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--fusion", required=True)
    parser.add_argument("--fusion-keyword", required=True)
    parser.add_argument("--qe-checkpoint", default="", help="Local COMET-QE checkpoint/directory")
    parser.add_argument("--precomputed-scores", default="", help="Optional JSONL with text/fusion/fusion_kw scores for smoke tests")
    parser.add_argument("--output", required=True)
    parser.add_argument("--detail-output", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--use-gpu", action="store_true")
    parser.add_argument("--qe-scope", choices=["all", "eligible"], default="all", help="all preserves the inherited scoring path; eligible scores only candidates allowed by the gate")
    args = parser.parse_args()

    sources_rows = read_jsonl(args.source_jsonl)
    gates = read_jsonl(args.gate_log)
    text = read_lines(args.text)
    fusion = read_lines(args.fusion)
    fusion_kw = read_lines(args.fusion_keyword)
    n = require_equal_lengths(source=sources_rows, gate=gates, text=text, fusion=fusion, fusion_kw=fusion_kw)
    for i, (source_row, gate_row) in enumerate(zip(sources_rows, gates)):
        if record_id(source_row, i) != record_id(gate_row, i):
            raise ValueError(f"Gate/source ID mismatch at row {i}")
    sources = [str(row.get("src_en", row.get("source", ""))) for row in sources_rows]

    if args.precomputed_scores:
        score_rows = read_jsonl(args.precomputed_scores)
        require_equal_lengths(source=sources_rows, scores=score_rows)
        scores = {
            "text": [float(row["text"]) for row in score_rows],
            "fusion": [float(row["fusion"]) for row in score_rows],
            "fusion_kw": [float(row["fusion_kw"]) for row in score_rows],
        }
    else:
        if not args.qe_checkpoint:
            raise ValueError("--qe-checkpoint is required unless --precomputed-scores is supplied")
        model = load_model(args.qe_checkpoint)
        scores = {}
        for name, translations in (("text", text), ("fusion", fusion), ("fusion_kw", fusion_kw)):
            indices = [i for i in range(n) if args.qe_scope == "all" or name != "text" or not gates[i].get("gate_on", False)]
            values = score(model, [sources[i] for i in indices], [translations[i] for i in indices], args.batch_size, args.use_gpu) if indices else []
            require_equal_lengths(indices=indices, scores=values)
            aligned = [None] * n
            for i, value in zip(indices, values):
                aligned[i] = value
            scores[name] = aligned

    candidates = {"text": text, "fusion": fusion, "fusion_kw": fusion_kw}
    final = []
    details = []
    for index in range(n):
        gate_on = bool(gates[index].get("gate_on", False))
        pool = ["fusion", "fusion_kw"] if gate_on else ["text", "fusion", "fusion_kw"]
        selected = max(pool, key=lambda name: scores[name][index])
        final.append(candidates[selected][index])
        details.append({
            "id": sources_rows[index].get("id", gates[index].get("id")),
            "gate_on": gate_on,
            "candidate_pool": pool,
            "picked": selected,
            "scores": {name: scores[name][index] for name in ("text", "fusion", "fusion_kw")},
            "translation": candidates[selected][index],
            "qe_scope": "precomputed" if args.precomputed_scores else args.qe_scope,
        })
    write_lines(args.output, final)
    write_jsonl(args.detail_output, details)
    print(f"[DONE] selected {n} final translations")


if __name__ == "__main__":
    main()
