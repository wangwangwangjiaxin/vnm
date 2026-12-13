#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
rm -rf .smoke
mkdir -p .smoke
python -m unittest discover -s tests -v
python scripts/selection/fit_gate_thresholds.py   --inputs examples/minimal/dev_retrieval.jsonl   --output .smoke/thresholds.json
python scripts/selection/apply_gate.py   --input examples/minimal/test_retrieval.jsonl   --thresholds .smoke/thresholds.json   --output .smoke/gate.jsonl
python scripts/selection/select_with_cometqe.py   --source-jsonl examples/minimal/source.jsonl   --gate-log .smoke/gate.jsonl   --text examples/minimal/text.txt   --fusion examples/minimal/fusion.txt   --fusion-keyword examples/minimal/fusion_kw.txt   --precomputed-scores examples/minimal/qe_scores.jsonl   --output .smoke/final.txt   --detail-output .smoke/detail.jsonl
python scripts/analysis/analyze_gate_stats.py   --gate-log .smoke/gate.jsonl   --selection-detail .smoke/detail.jsonl
python tools/check_reported_results.py
echo "[PASS] lightweight smoke test completed"
