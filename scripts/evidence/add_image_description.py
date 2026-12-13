#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from vnm.io import read_jsonl, write_jsonl


def parse_json(text: str) -> dict:
    value = str(text or "").strip()
    value = re.sub(r"^```(?:json)?", "", value, flags=re.IGNORECASE).strip()
    value = re.sub(r"```$", "", value).strip()
    for candidate in (value, re.search(r"\{.*\}", value, flags=re.DOTALL).group(0) if re.search(r"\{.*\}", value, flags=re.DOTALL) else ""):
        if not candidate:
            continue
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a short English image description with Qwen3-VL.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    import torch
    from PIL import Image
    from tqdm import tqdm
    from transformers import AutoProcessor
    try:
        from transformers import Qwen3VLForConditionalGeneration as ModelClass
    except ImportError:
        from transformers import AutoModelForMultimodalLM as ModelClass  # type: ignore

    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    model = ModelClass.from_pretrained(args.model_path, dtype="auto", device_map="auto", trust_remote_code=True).eval()
    rows = read_jsonl(args.input)
    completed: dict[str, dict] = {}
    if args.resume and Path(args.output).exists():
        for row in read_jsonl(args.output):
            completed[str(row.get("id"))] = row

    output_rows = []
    prompt = (
        "You are a vision assistant. Look only at the provided image. "
        "Write a short English description of the visible content (at most 15 words) and extract 5-12 lowercase English keywords. "
        'Return only JSON: {"caption_en":"...","keywords_en":["..."]}.'
    )
    for row in tqdm(rows, desc="image descriptions"):
        key = str(row.get("id"))
        if key in completed:
            output_rows.append(completed[key])
            continue
        image_path = Path(str(row.get("image", "")))
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found for {key}: {image_path}")
        with Image.open(image_path) as image_handle:
            image = image_handle.convert("RGB")
            messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt")
            inputs = {name: value.to(model.device) for name, value in inputs.items()}
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            prompt_length = inputs["input_ids"].shape[1]
            decoded = processor.batch_decode(generated[:, prompt_length:], skip_special_tokens=True)[0]
        parsed = parse_json(decoded)
        caption = " ".join(str(parsed.get("caption_en", "")).split())
        keywords = parsed.get("keywords_en", [])
        if not isinstance(keywords, list):
            keywords = []
        out = dict(row)
        out["image_description_en"] = caption
        out["image_keywords_en"] = list(dict.fromkeys(" ".join(str(item).lower().split()) for item in keywords if str(item).strip()))[:20]
        output_rows.append(out)
        if args.resume:
            write_jsonl(args.output, output_rows)
    write_jsonl(args.output, output_rows)
    print(f"[DONE] wrote {len(output_rows)} records to {args.output}")


if __name__ == "__main__":
    main()
