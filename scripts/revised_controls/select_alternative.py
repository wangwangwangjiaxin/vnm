#!/usr/bin/env python3
"""Reference fixed, random, and externally scored selection over frozen pools."""
import argparse
import math
import random
from vnm.io import read_jsonl, read_lines, write_jsonl, write_lines, require_equal_lengths, record_id


def select(rows, candidates, mode, seed=42, external=None):
    n = require_equal_lengths(gate=rows, **candidates)
    if mode == 'external':
        require_equal_lengths(gate=rows, scores=external)
    rng = random.Random(seed)
    out = []
    for i in range(n):
        row = rows[i]
        pool = ['fusion', 'fusion_kw'] if row['gate_on'] else ['text','fusion','fusion_kw']
        if mode == 'random':
            choice = rng.choice(pool)
        elif mode == 'external':
            if record_id(external[i]) != record_id(row):
                raise ValueError(f'Score IDs not aligned at {i}')
            scores = {k: float(external[i][k]) for k in pool}
            if not all(math.isfinite(v) for v in scores.values()):
                raise ValueError(f'Nonfinite external score at {i}')
            choice = max(pool, key=scores.__getitem__)
        else:
            choice = mode.removeprefix('fixed-')
        out.append({'id':record_id(row), 'candidate_pool':pool, 'picked':choice, 'translation':candidates[choice][i], 'selector':mode, 'seed':seed})
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gate-log', required=True)
    for key in ('text','fusion','fusion-kw'):
        p.add_argument('--'+key, required=True)
    p.add_argument('--mode', choices=['fixed-fusion','fixed-fusion_kw','random','external'], required=True)
    p.add_argument('--external-scores', help='JSONL: id and higher-is-better scores for text, fusion, fusion_kw')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--output', required=True)
    p.add_argument('--detail-output', required=True)
    a=p.parse_args()
    if a.mode=='external' and not a.external_scores:
        p.error('--external-scores required for external selection')
    rows=select(read_jsonl(a.gate_log), {k:read_lines(getattr(a,k)) for k in ('text','fusion','fusion_kw')}, a.mode,a.seed,read_jsonl(a.external_scores) if a.external_scores else None)
    write_lines(a.output,[r['translation'] for r in rows]); write_jsonl(a.detail_output,rows)


if __name__=='__main__':
    main()
