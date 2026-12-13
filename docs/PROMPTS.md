# Prompt templates

The executable prompt strings are defined in:

- `scripts/evidence/distill_prior.py`
- `scripts/evidence/add_image_description.py`
- `scripts/generation/translate_candidates.py`
- `scripts/baselines/direct_multimodal.py`

## Prior distillation

The model receives the English source and the top four filtered bilingual neighbors. It must return one JSON object containing `src_keywords` and `lexicon`. The prompt asks it to copy target candidates from retrieved target sentences. The code then enforces this requirement deterministically with contiguous-token matching; unsupported model outputs are removed.

## Translation

All three candidates use the same system instruction and greedy decoding. They differ only in evidence:

- `text`: text-retrieval prior;
- `fusion`: visually refined fusion-retrieval prior;
- `fusion_kw`: fusion-retrieval prior plus local visual keywords.

Hints are explicitly described as optional disambiguation cues and are not allowed to override the English source sentence.

## Image description

Qwen3-VL produces a short English description and a keyword list from the current image. A deterministic extractor uses source-description overlap first and falls back conservatively when overlap is sparse.
