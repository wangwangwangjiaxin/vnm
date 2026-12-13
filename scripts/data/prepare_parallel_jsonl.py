#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from vnm.io import write_jsonl
from vnm.languages import normalize_lang


def read_nonempty(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as handle:
        return [line.rstrip("\n") for line in handle]


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the normalized VISTA JSONL schema from aligned text/image lists.")
    parser.add_argument("--source", required=True, help="English source sentences, one per line")
    parser.add_argument("--target", required=True, help="Target translations, one per line")
    parser.add_argument("--images", default="", help="Optional image paths or image identifiers, one per line")
    parser.add_argument("--ids", default="", help="Optional stable ids, one per line")
    parser.add_argument("--lang", required=True, help="bn/hi/ml/ha/kr/ti/uy/de/fr/cs")
    parser.add_argument("--split", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    sources = read_nonempty(Path(args.source))
    targets = read_nonempty(Path(args.target))
    if len(sources) != len(targets):
        raise ValueError(f"source={len(sources)} and target={len(targets)} are not aligned")
    images = read_nonempty(Path(args.images)) if args.images else [""] * len(sources)
    ids = read_nonempty(Path(args.ids)) if args.ids else [str(i) for i in range(len(sources))]
    if len(images) != len(sources) or len(ids) != len(sources):
        raise ValueError("source, target, image, and id files must have equal line counts")

    lang = normalize_lang(args.lang)
    rows = []
    for index, (sample_id, source, target, image) in enumerate(zip(ids, sources, targets, images)):
        rows.append({
            "id": f"{lang}:{args.split}:{sample_id}",
            "lang": lang,
            "split": args.split,
            "sample_index": index,
            "image_id": Path(image).stem if image else str(sample_id),
            "image": image,
            "src_en": source,
            "target": target,
        })
    write_jsonl(args.output, rows)
    print(f"[DONE] wrote {len(rows)} records to {args.output}")


if __name__ == "__main__":
    main()
