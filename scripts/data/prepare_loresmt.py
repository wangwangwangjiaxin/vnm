#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from vnm.io import write_jsonl
from vnm.languages import normalize_lang


def first(row: dict[str, Any], keys: list[str]) -> str:
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            return str(value)
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize LoResMT or UMMT JSON/JSONL records for VISTA.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--lang", required=True, help="ha/kr/ti/uy")
    parser.add_argument("--split", required=True)
    parser.add_argument("--images-root", default="")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    path = Path(args.input)
    if path.suffix.lower() == ".jsonl":
        raw = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            raw = raw.get("data", raw.get("records", []))
    if not isinstance(raw, list):
        raise ValueError("Input must contain a list of records")

    lang = normalize_lang(args.lang)
    rows = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        source = first(item, ["source", "src_en", "src", "english", "en"])
        target = first(item, ["target", "tgt", lang, "translation"])
        image_value = first(item, ["image", "image_path", "img", "image_id"])
        image = str(Path(args.images_root) / image_value) if args.images_root and image_value else image_value
        sample_id = first(item, ["id", "sample_id", "uid"]) or str(index)
        rows.append({
            "id": f"{lang}:{args.split}:{sample_id}",
            "lang": lang,
            "split": args.split,
            "sample_index": index,
            "image_id": Path(image_value).stem if image_value else sample_id,
            "image": image,
            "src_en": source,
            "target": target,
        })
    write_jsonl(args.output, rows)
    print(f"[DONE] wrote {len(rows)} records to {args.output}")


if __name__ == "__main__":
    main()
