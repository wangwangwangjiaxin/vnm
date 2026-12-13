#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from vnm.clip import encode_images, encode_texts, load_open_clip
from vnm.io import read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the bilingual visual-memory OpenCLIP index.")
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-name", default="ViT-H-14")
    parser.add_argument("--pretrained", default="laion2b_s32b_b79k")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--text-batch-size", type=int, default=128)
    parser.add_argument("--image-batch-size", type=int, default=64)
    args = parser.parse_args()

    rows = read_jsonl(args.train_jsonl)
    texts = [str(row.get("src_en", "")) for row in rows]
    images = [str(row.get("image", "")) for row in rows]
    if any(not value for value in images):
        raise ValueError("Every training row must contain an image path")

    model, preprocess, tokenizer = load_open_clip(args.model_name, args.pretrained, args.device)
    text_embeddings = encode_texts(model, tokenizer, texts, args.device, args.text_batch_size)
    image_embeddings = encode_images(model, preprocess, images, args.device, args.image_batch_size)

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "text_embeddings.npy", text_embeddings.astype("float32"))
    np.save(output / "image_embeddings.npy", image_embeddings.astype("float32"))
    write_jsonl(output / "memory.jsonl", rows)
    (output / "index_config.json").write_text(json.dumps({
        "model_name": args.model_name,
        "pretrained": args.pretrained,
        "n_records": len(rows),
        "embedding_dim": int(text_embeddings.shape[1]),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] indexed {len(rows)} memory records in {output}")


if __name__ == "__main__":
    main()
