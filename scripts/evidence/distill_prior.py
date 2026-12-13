#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from vnm.io import read_jsonl, write_jsonl
from vnm.prior import extract_json_object, validate_prior

SYSTEM_PROMPT = """/no_think
You construct auditable translation hints from retrieved bilingual examples.
Return exactly one JSON object with fields src_keywords and lexicon.
src_keywords must contain 3-8 lowercase English content words from the source sentence.
lexicon maps each source keyword to target-language words or short contiguous phrases.
Every target candidate must be copied exactly from one of the retrieved target sentences. Do not invent candidates.
Use an empty list when no supported candidate exists.
"""


def make_user_prompt(row: dict, neighbor_k: int) -> str:
    neighbors = list(row.get("retrieved", []))[:neighbor_k]
    examples = []
    for index, neighbor in enumerate(neighbors, start=1):
        examples.append(f"[{index}] EN: {neighbor.get('en_text', '')}\n[{index}] TARGET: {neighbor.get('target', '')}")
    return "SOURCE ENGLISH:\n" + str(row.get("src_en", "")) + "\n\nRETRIEVED EXAMPLES:\n" + "\n\n".join(examples)


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill copy-constrained translation priors from retrieved neighbors.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--neighbor-k", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, device_map="auto", torch_dtype="auto", trust_remote_code=True).eval()
    rows = read_jsonl(args.input)
    completed: dict[str, dict] = {}
    if args.resume and Path(args.output).exists():
        completed = {str(row.get("id")): row for row in read_jsonl(args.output)}
    output_rows = []

    for row in tqdm(rows, desc="prior distillation"):
        key = str(row.get("id"))
        if key in completed:
            output_rows.append(completed[key])
            continue
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": make_user_prompt(row, args.neighbor_k)},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=4096).to(model.device)
        with torch.inference_mode():
            generated = model.generate(**encoded, max_new_tokens=args.max_new_tokens, do_sample=False)
        output_ids = generated[0, encoded["input_ids"].shape[1] :]
        raw = tokenizer.decode(output_ids, skip_special_tokens=True)
        retrieved_targets = [str(item.get("target", "")) for item in list(row.get("retrieved", []))[: args.neighbor_k]]
        prior = validate_prior(extract_json_object(raw), retrieved_targets)
        out = dict(row)
        out["prior"] = prior
        output_rows.append(out)
        if args.resume:
            write_jsonl(args.output, output_rows)
    write_jsonl(args.output, output_rows)
    print(f"[DONE] wrote {len(output_rows)} records to {args.output}")


if __name__ == "__main__":
    main()
