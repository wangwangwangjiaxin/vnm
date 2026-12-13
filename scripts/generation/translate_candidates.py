#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path

from vnm.io import read_jsonl, write_jsonl, write_lines
from vnm.languages import language_name, normalize_lang

SYSTEM_PROMPT = """/no_think
You are a professional translator.
Translate the English source sentence into {language}.
Rules:
1. Do not add objects, attributes, actions, or relations unsupported by the source.
2. Hints are optional disambiguation cues; if a hint conflicts with the source, follow the source.
3. Output only one translation in {language}, with no explanation.
4. Do not output any thinking trace.
"""


def clean_output(text: str) -> str:
    value = re.sub(r"<think>.*?</think>", "", str(text or ""), flags=re.DOTALL | re.IGNORECASE)
    value = re.sub(r"</?think>", "", value, flags=re.IGNORECASE)
    for line in value.replace("\r", "\n").split("\n"):
        if line.strip():
            return " ".join(line.split())
    return ""


def user_prompt(source: str, language: str, strong: str = "", keywords: str = "") -> str:
    parts = [f"SOURCE (English):\n{source}"]
    if keywords:
        parts.append(f"VISUAL KEYWORDS (weak, disambiguation only):\n{keywords}")
    if strong:
        parts.append(f"RETRIEVED TRANSLATION HINTS (copy-constrained, optional):\n{strong}")
    parts.append(f"Translate into {language}.")
    return "\n\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the three VISTA candidates: text, fusion, and fusion+keyword.")
    parser.add_argument("--input", required=True, help="Merged evidence JSONL")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--lang", required=True)
    parser.add_argument("--max-input-tokens", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-samples", type=int, default=-1)
    args = parser.parse_args()

    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    lang = normalize_lang(args.lang)
    target_name = language_name(lang)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, device_map="auto", torch_dtype="auto", trust_remote_code=True).eval()
    rows = read_jsonl(args.input)
    if args.max_samples > 0:
        rows = rows[: args.max_samples]

    system = SYSTEM_PROMPT.format(language=target_name)
    outputs = {"text": [], "fusion": [], "fusion_kw": []}
    details = []
    for row in tqdm(rows, desc=f"translate en-{lang}"):
        source = str(row.get("src_en", ""))
        prompts = {
            "text": user_prompt(source, target_name, strong=str(row.get("text_strong_hints", ""))),
            "fusion": user_prompt(source, target_name, strong=str(row.get("fusion_strong_hints", ""))),
            "fusion_kw": user_prompt(
                source,
                target_name,
                strong=str(row.get("fusion_strong_hints", "")),
                keywords=str(row.get("local_kw_hint_en", "")),
            ),
        }
        row_detail = {"id": row.get("id"), "lang": lang, "source": source, "candidates": {}}
        for mode, prompt in prompts.items():
            messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
            chat = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            encoded = tokenizer(chat, return_tensors="pt", truncation=True, max_length=args.max_input_tokens).to(model.device)
            with torch.inference_mode():
                generated = model.generate(**encoded, max_new_tokens=args.max_new_tokens, do_sample=False)
            output_ids = generated[0, encoded["input_ids"].shape[1] :]
            translation = clean_output(tokenizer.decode(output_ids, skip_special_tokens=True))
            outputs[mode].append(translation)
            row_detail["candidates"][mode] = translation
        details.append(row_detail)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for mode, lines in outputs.items():
        write_lines(output_dir / f"{mode}.txt", lines)
    write_jsonl(output_dir / "candidates.jsonl", details)
    print(f"[DONE] wrote three candidate files for {len(rows)} records to {output_dir}")


if __name__ == "__main__":
    main()
