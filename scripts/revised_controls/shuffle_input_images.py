#!/usr/bin/env python3
"""Reference control: permute real images, preserving text, IDs and references."""
import argparse
import random
from collections import defaultdict
from vnm.io import read_jsonl, write_jsonl, record_id


def shuffled_images(rows, seed=42):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if not row.get('image'):
            raise ValueError(f'Missing image: {record_id(row, i)}')
        groups[(row.get('lang'), row.get('split'))].append(i)
    out = [dict(row) for row in rows]
    for group, indices in groups.items():
        buckets = defaultdict(list)
        for i in indices:
            buckets[str(rows[i].get('image_id') or rows[i]['image'])].append(i)
        n = len(indices)
        shift = max(map(len, buckets.values()))
        if 2 * shift > n:
            raise ValueError(f'No distinct-image permutation possible in group {group}')
        ordered = []
        keys = list(buckets)
        rng.shuffle(keys)
        for key in keys:
            rng.shuffle(buckets[key])
            ordered.extend(buckets[key])
        for i, j in zip(ordered, ordered[shift:] + ordered[:shift]):
            out[i]['image'] = rows[j]['image']
            out[i]['image_id'] = rows[j].get('image_id') or rows[j]['image']
            out[i]['shuffle_donor_id'] = record_id(rows[j], j)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    write_jsonl(a.output, shuffled_images(read_jsonl(a.input), a.seed))


if __name__ == '__main__':
    main()
