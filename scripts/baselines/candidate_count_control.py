#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from vnm.io import read_jsonl, write_jsonl, write_lines
from vnm.languages import language_name, normalize_lang
from vnm.qe import load_model, score

SYSTEM = """/no_think
You are a professional translator. Translate the English source into {language}.
Do not add unsupported content. Optional retrieved hints may only disambiguate the source.
Output only one translation in {language}, with no explanation or thinking trace.
"""


def clean(text: str) -> str:
    value = re.sub(r"<think>.*?</think>", "", str(text or ""), flags=re.DOTALL | re.IGNORECASE)
    value = re.sub(r"</?think>", "", value, flags=re.IGNORECASE)
    return next((" ".join(line.split()) for line in value.replace("\r", "\n").split("\n") if line.strip()), "")


def main() -> None:
    parser = argparse.ArgumentParser(description="Three-candidate Direct-3+QE or Text-RAG-3+QE control.")
    parser.add_argument("--input", required=True, help="Normalized or merged-evidence JSONL")
    parser.add_argument("--mode", choices=["direct", "text"], required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--qe-checkpoint", required=True)
    parser.add_argument("--lang", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--detail-output", required=True)
    parser.add_argument("--num-candidates", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-input-tokens", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--use-gpu", action="store_true")
    args = parser.parse_args()

    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    lang = normalize_lang(args.lang)
    target = language_name(lang)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, device_map="auto", torch_dtype="auto", trust_remote_code=True).eval()
    rows = read_jsonl(args.input)
    all_candidates: list[list[str]] = []
    sources: list[str] = []
    system = SYSTEM.format(language=target)
    for row in tqdm(rows, desc=f"{args.mode}-3 candidates"):
        source = str(row.get("src_en", ""))
        sources.append(source)
        hint = str(row.get("text_strong_hints", row.get("prior", {}).get("strong_hints", ""))) if args.mode == "text" else ""
        user = f"SOURCE (English):\n{source}"
        if hint:
            user += f"\n\nRETRIEVED TRANSLATION HINTS (optional):\n{hint}"
        user += f"\n\nTranslate into {target}."
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        chat = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        encoded = tokenizer(chat, return_tensors="pt", truncation=True, max_length=args.max_input_tokens).to(model.device)
        row_candidates = []
        for _ in range(args.num_candidates):
            with torch.inference_mode():
                generated = model.generate(**encoded, max_new_tokens=args.max_new_tokens, do_sample=True, temperature=args.temperature, top_p=args.top_p)
            row_candidates.append(clean(tokenizer.decode(generated[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True)))
        all_candidates.append(row_candidates)

    qe = load_model(args.qe_checkpoint)
    candidate_scores: list[list[float]] = [[0.0] * args.num_candidates for _ in rows]
    for candidate_index in range(args.num_candidates):
        translations = [row[candidate_index] for row in all_candidates]
        scores = score(qe, sources, translations, args.batch_size, args.use_gpu)
        for row_index, value in enumerate(scores):
            candidate_scores[row_index][candidate_index] = value
    final = []
    details = []
    for index, candidates in enumerate(all_candidates):
        picked = max(range(args.num_candidates), key=lambda j: candidate_scores[index][j])
        final.append(candidates[picked])
        details.append({"id": rows[index].get("id"), "mode": args.mode, "seed": args.seed, "candidates": candidates, "scores": candidate_scores[index], "picked_index": picked})
    write_lines(args.output, final)
    write_jsonl(args.detail_output, details)
    print(f"[DONE] selected {len(final)} outputs from {args.num_candidates} sampled candidates")


if __name__ == "__main__":
    main()
