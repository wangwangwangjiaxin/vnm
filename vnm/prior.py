from __future__ import annotations

import json
import re
import string
from typing import Any, Iterable


def extract_json_object(text: str) -> dict[str, Any]:
    value = str(text or "").strip()
    value = re.sub(r"^```(?:json)?", "", value, flags=re.IGNORECASE).strip()
    value = re.sub(r"```$", "", value).strip()
    candidates = [value]
    match = re.search(r"\{.*\}", value, flags=re.DOTALL)
    if match:
        candidates.append(match.group(0))
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return {}


def _tokens(text: str) -> list[str]:
    table = str.maketrans({char: " " for char in string.punctuation})
    return str(text or "").lower().translate(table).split()


def copied_contiguous(candidate: str, targets: Iterable[str]) -> bool:
    candidate_tokens = _tokens(candidate)
    if not candidate_tokens:
        return False
    width = len(candidate_tokens)
    for target in targets:
        target_tokens = _tokens(target)
        for start in range(0, len(target_tokens) - width + 1):
            if target_tokens[start : start + width] == candidate_tokens:
                return True
    return False


def validate_prior(raw_prior: dict[str, Any], retrieved_targets: Iterable[str], max_keywords: int = 8, max_candidates: int = 20) -> dict[str, Any]:
    targets = [str(value) for value in retrieved_targets if str(value).strip()]
    keywords_raw = raw_prior.get("src_keywords", [])
    keywords = [str(value).strip().lower() for value in keywords_raw if str(value).strip()] if isinstance(keywords_raw, list) else []
    keywords = list(dict.fromkeys(keywords))[:max_keywords]

    raw_lexicon = raw_prior.get("lexicon", {})
    lexicon: dict[str, list[str]] = {}
    flat: list[str] = []
    if isinstance(raw_lexicon, dict):
        for key, values in raw_lexicon.items():
            keyword = str(key).strip().lower()
            if not keyword:
                continue
            if isinstance(values, str):
                candidates = [values]
            elif isinstance(values, list):
                candidates = [str(value) for value in values]
            else:
                continue
            accepted: list[str] = []
            for candidate in candidates:
                candidate = " ".join(candidate.split()).strip()
                if candidate and copied_contiguous(candidate, targets):
                    accepted.append(candidate)
            accepted = list(dict.fromkeys(accepted))
            if accepted:
                lexicon[keyword] = accepted
                flat.extend(accepted)

    flat = list(dict.fromkeys(flat))[:max_candidates]
    strong_hints = "Candidate target words/phrases (copy-only, disambiguation only): " + ", ".join(flat) if flat else ""
    return {"src_keywords": keywords, "lexicon": lexicon, "strong_hints": strong_hints}
