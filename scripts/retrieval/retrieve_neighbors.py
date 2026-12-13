#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from vnm.clip import encode_images, encode_texts, load_open_clip
from vnm.io import read_jsonl, write_jsonl
from vnm.retrieval import fusion_score


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieve text, image, or text-dominant fusion neighbors.")
    parser.add_argument("--query-jsonl", required=True)
    parser.add_argument("--index-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=["text", "image", "fusion"], default="fusion")
    parser.add_argument("--alpha", type=float, default=0.90)
    parser.add_argument("--pool-size", type=int, default=200)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--text-batch-size", type=int, default=128)
    parser.add_argument("--image-batch-size", type=int, default=64)
    args = parser.parse_args()

    index_dir = Path(args.index_dir)
    config = json.loads((index_dir / "index_config.json").read_text(encoding="utf-8"))
    memory = read_jsonl(index_dir / "memory.jsonl")
    memory_text = np.load(index_dir / "text_embeddings.npy", mmap_mode="r")
    memory_image = np.load(index_dir / "image_embeddings.npy", mmap_mode="r")
    queries = read_jsonl(args.query_jsonl)

    model, preprocess, tokenizer = load_open_clip(config["model_name"], config["pretrained"], args.device)
    query_text = encode_texts(model, tokenizer, [str(row.get("src_en", "")) for row in queries], args.device, args.text_batch_size)
    query_image = encode_images(model, preprocess, [str(row.get("image", "")) for row in queries], args.device, args.image_batch_size)

    text_scores = query_text @ memory_text.T
    image_scores = query_image @ memory_image.T
    if args.mode == "text":
        scores = text_scores
    elif args.mode == "image":
        scores = image_scores
    else:
        scores = args.alpha * text_scores + (1.0 - args.alpha) * image_scores

    pool_size = min(args.pool_size, len(memory))
    results = []
    for query_index, query in enumerate(queries):
        candidate_indices = np.argpartition(-scores[query_index], pool_size - 1)[:pool_size]
        candidate_indices = candidate_indices[np.argsort(-scores[query_index][candidate_indices])]
        retrieved = []
        for rank, memory_index in enumerate(candidate_indices, start=1):
            record = memory[int(memory_index)]
            retrieved.append({
                "rank": rank,
                "id": record.get("id"),
                "image_id": record.get("image_id", record.get("image")),
                "en_text": record.get("src_en", ""),
                "target": record.get("target", record.get("tgt", "")),
                "score": float(scores[query_index, memory_index]),
                "text_score": float(text_scores[query_index, memory_index]),
                "image_score": float(image_scores[query_index, memory_index]),
            })
        output_row = dict(query)
        output_row.update({"retrieval_mode": args.mode, "alpha": args.alpha, "retrieved": retrieved})
        results.append(output_row)
    write_jsonl(args.output, results)
    print(f"[DONE] retrieved {pool_size} neighbors for {len(results)} queries")


if __name__ == "__main__":
    main()
