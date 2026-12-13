#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from vnm.io import write_jsonl
from vnm.languages import normalize_lang


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a WMT24 Visual Genome CSV split to normalized VISTA JSONL.")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--lang", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--source-column", default="en")
    parser.add_argument("--target-column", required=True)
    parser.add_argument("--image-column", default="image_id")
    parser.add_argument("--id-column", default="")
    parser.add_argument("--images-root", default="")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    lang = normalize_lang(args.lang)
    rows = []
    with Path(args.csv).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {args.source_column, args.target_column, args.image_column}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing CSV columns: {sorted(missing)}")
        for index, item in enumerate(reader):
            image_id = str(item[args.image_column]).strip()
            image = str(Path(args.images_root) / image_id) if args.images_root else image_id
            sample_id = str(item.get(args.id_column, index)).strip() if args.id_column else str(index)
            rows.append({
                "id": f"{lang}:{args.split}:{sample_id}",
                "lang": lang,
                "split": args.split,
                "sample_index": index,
                "image_id": Path(image_id).stem,
                "image": image,
                "src_en": str(item[args.source_column]).strip(),
                "target": str(item[args.target_column]).strip(),
            })
    write_jsonl(args.output, rows)
    print(f"[DONE] wrote {len(rows)} records to {args.output}")


if __name__ == "__main__":
    main()
