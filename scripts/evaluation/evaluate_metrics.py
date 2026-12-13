#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from vnm.io import read_lines, require_equal_lengths
from vnm.qe import extract_scores, resolve_checkpoint


def load_comet(path: str):
    try:
        from comet import load_from_checkpoint
    except ImportError:
        from comet.models import load_from_checkpoint  # type: ignore
    return load_from_checkpoint(str(resolve_checkpoint(path))).eval()


def predict(model, samples: list[dict], batch_size: int, use_gpu: bool) -> list[float]:
    import torch

    if use_gpu and torch.cuda.is_available():
        try:
            result = model.predict(samples, batch_size=batch_size, gpus=1, progress_bar=True)
        except TypeError:
            result = model.predict(samples, batch_size=batch_size, accelerator="gpu", devices=1)
    else:
        try:
            result = model.predict(samples, batch_size=batch_size, gpus=0, progress_bar=True)
        except TypeError:
            result = model.predict(samples, batch_size=batch_size, accelerator="cpu", devices=1)
    return extract_scores(result)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BLEU, chrF++, COMET, and XCOMET.")
    parser.add_argument("--system", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--comet-checkpoint", default="")
    parser.add_argument("--xcomet-checkpoint", default="")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--use-gpu", action="store_true")
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    import sacrebleu

    systems = read_lines(args.system)
    references = read_lines(args.reference)
    sources = read_lines(args.source)
    require_equal_lengths(system=systems, reference=references, source=sources)
    bleu = sacrebleu.corpus_bleu(systems, [references]).score
    chrf = sacrebleu.corpus_chrf(systems, [references], beta=2, word_order=2, eps_smoothing=True).score
    result = {"n": len(systems), "BLEU": float(bleu), "chrF++": float(chrf)}

    samples = [{"src": source, "mt": system, "ref": reference} for source, system, reference in zip(sources, systems, references)]
    if args.comet_checkpoint:
        scores = predict(load_comet(args.comet_checkpoint), samples, args.batch_size, args.use_gpu)
        result["COMET"] = sum(scores) / max(1, len(scores))
        result["COMET_segment_scores"] = scores
    if args.xcomet_checkpoint:
        scores = predict(load_comet(args.xcomet_checkpoint), samples, args.batch_size, args.use_gpu)
        result["XCOMET"] = sum(scores) / max(1, len(scores))
        result["XCOMET_segment_scores"] = scores

    compact = {key: value for key, value in result.items() if not key.endswith("_segment_scores")}
    print(json.dumps(compact, indent=2, ensure_ascii=False))
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
