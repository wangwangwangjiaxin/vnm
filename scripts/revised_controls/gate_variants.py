#!/usr/bin/env python3
"""Reference controls using fixed candidates and frozen full-gate feature logs."""
import argparse
import random
from vnm.gate import FEATURES, decide
from vnm.io import read_jsonl, write_jsonl


def variant(rows, mode, feature=None, seed=42):
    if mode in ('leave-one-out', 'single') and feature not in FEATURES:
        raise ValueError('A valid feature is required')
    rng = random.Random(seed)
    selected = set()
    if mode == 'random':
        # Exact rate matching within the supplied evaluation file.
        selected = set(rng.sample(range(len(rows)), sum(bool(r['gate_on']) for r in rows)))
    out = []
    for i, row in enumerate(rows):
        features, thresholds = row['features'], row['thresholds']
        if mode == 'full':
            on = decide(features, thresholds)[0]
        elif mode == 'always-keep':
            on = False
        elif mode == 'always-remove':
            on = True
        elif mode == 'random':
            on = i in selected
        else:
            active = [f for f in FEATURES if f != feature] if mode == 'leave-one-out' else [feature]
            eps = 1e-12
            on = features['has_k'] >= .5 and all(
                features[f] <= thresholds[f] + eps if f == 'entropy' else features[f] + eps >= thresholds[f]
                for f in active)
        out.append(dict(row, gate_on=on, gate_reason=f'reference_{mode}', variant_feature=feature, variant_seed=seed))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True, help='Full gate JSONL from apply_gate.py')
    p.add_argument('--output', required=True)
    p.add_argument('--mode', required=True, choices=['full','leave-one-out','single','always-keep','always-remove','random'])
    p.add_argument('--feature', choices=FEATURES)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    write_jsonl(a.output, variant(read_jsonl(a.input), a.mode, a.feature, a.seed))


if __name__ == '__main__':
    main()
