from __future__ import annotations

import math
import re
import string
from typing import Any, Iterable

_SPACE_RE = re.compile(r"\s+")


def canonical_text(text: str) -> str:
    text = str(text or "").lower().translate(str.maketrans("", "", string.punctuation))
    return _SPACE_RE.sub(" ", text).strip()


def char_trigrams(text: str) -> set[str]:
    normalized = canonical_text(text).replace(" ", "_")
    if len(normalized) < 3:
        return {normalized} if normalized else set()
    return {normalized[i : i + 3] for i in range(len(normalized) - 2)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def fusion_score(text_similarity: float, image_similarity: float, alpha: float) -> float:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    return alpha * float(text_similarity) + (1.0 - alpha) * float(image_similarity)


def is_leakage(query: dict[str, Any], neighbor: dict[str, Any], duplicate_threshold: float = 0.85) -> tuple[bool, str]:
    query_image = query.get("image_id", query.get("image"))
    neighbor_image = neighbor.get("image_id", neighbor.get("image"))
    if query_image not in (None, "") and neighbor_image not in (None, "") and str(query_image) == str(neighbor_image):
        return True, "same_image"

    query_text = str(query.get("src_en", query.get("source", query.get("src", ""))))
    neighbor_text = str(neighbor.get("en_text", neighbor.get("src_en", neighbor.get("source", neighbor.get("src", "")))))
    if canonical_text(query_text) and canonical_text(query_text) == canonical_text(neighbor_text):
        return True, "identical_caption"

    similarity = jaccard(char_trigrams(query_text), char_trigrams(neighbor_text))
    if similarity >= duplicate_threshold:
        return True, "near_duplicate"
    return False, "ok"


def filter_and_refill(
    query: dict[str, Any],
    ranked_neighbors: Iterable[dict[str, Any]],
    final_k: int,
    duplicate_threshold: float = 0.85,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    if final_k <= 0:
        raise ValueError("final_k must be positive")
    kept: list[dict[str, Any]] = []
    counts = {"same_image": 0, "identical_caption": 0, "near_duplicate": 0}
    for neighbor in ranked_neighbors:
        blocked, reason = is_leakage(query, neighbor, duplicate_threshold=duplicate_threshold)
        if blocked:
            counts[reason] += 1
            continue
        kept.append(neighbor)
        if len(kept) == final_k:
            break
    return kept, counts
