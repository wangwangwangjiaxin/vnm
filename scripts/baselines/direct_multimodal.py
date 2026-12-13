#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path

from vnm.io import read_jsonl, write_lines
from vnm.languages import language_name, normalize_lang


def clean(text: str) -> str:
    value = re.sub(r"<think>.*?</think>", "", str(text or ""), flags=re.DOTALL | re.IGNORECASE)
    value = re.sub(r"</?think>", "", value, flags=re.IGNORECASE)
    for line in value.replace("\r", "\n").split("\n"):
        if line.strip():
            return " ".join(line.split())
    return ""


def load_model(model_path: str):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    errors = []
    for class_name in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText", "AutoModelForVision2Seq", "AutoModelForCausalLM"):
        try:
            import transformers
            model_class = getattr(transformers, class_name)
            model = model_class.from_pretrained(model_path, device_map="auto", torch_dtype="auto", trust_remote_code=True).eval()
            return model, processor
        except Exception as exc:
            errors.append(f"{class_name}: {exc}")
    raise RuntimeError("Unable to load multimodal model. " + " | ".join(errors))


def main() -> None:
    parser = argparse.ArgumentParser(description="Direct image-conditioned multimodal translation baseline.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--lang", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()

    import torch
    from PIL import Image
    from tqdm import tqdm

    lang = normalize_lang(args.lang)
    target = language_name(lang)
    model, processor = load_model(args.model_path)
    rows = read_jsonl(args.input)
    outputs = []
    instruction = (
        f"/no_think\nTranslate the English sentence into {target}. "
        "Use the image only as weak context for disambiguation. Do not add unsupported content. "
        f"Output only the translation in {target}."
    )
    for row in tqdm(rows, desc=f"direct multimodal en-{lang}"):
        image_path = Path(str(row.get("image", "")))
        if not image_path.exists():
            raise FileNotFoundError(image_path)
        with Image.open(image_path) as image_handle:
            image = image_handle.convert("RGB")
            text_prompt = instruction + "\nSOURCE (English): " + str(row.get("src_en", ""))
            messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text_prompt}]}]
            chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[chat], images=[image], return_tensors="pt", padding=True)
            inputs = {name: value.to(model.device) for name, value in inputs.items()}
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            prompt_length = inputs["input_ids"].shape[1]
            decoded = processor.batch_decode(generated[:, prompt_length:], skip_special_tokens=True)[0]
            outputs.append(clean(decoded))
    write_lines(args.output, outputs)
    print(f"[DONE] wrote {len(outputs)} translations to {args.output}")


if __name__ == "__main__":
    main()
