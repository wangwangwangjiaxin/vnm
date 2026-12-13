from __future__ import annotations

import math
import string
from dataclasses import dataclass
from typing import Any, Iterable

STOPWORDS = {
    "a", "an", "the", "this", "that", "these", "those", "is", "are", "was", "were", "be", "been",
    "of", "to", "in", "on", "at", "for", "with", "and", "or", "as", "by", "from", "it", "its",
    "there", "here", "his", "her", "their", "my", "your", "our", "but", "into", "over", "under",
    "near", "after", "before", "during", "while",
}
FEATURES = ("margin", "entropy", "tail", "overlap", "agreement")


def tokenize(text: str) -> list[str]:
    normalized = str(text or "").lower().translate(str.maketrans("", "", string.punctuation))
    return [token for token in normalized.split() if token and token not in STOPWORDS]


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _softmax(values: list[float], tau: float) -> list[float]:
    if not values:
        return []
    tau = max(float(tau), 1e-8)
    maximum = max(values)
    exponentials = [math.exp((value - maximum) / tau) for value in values]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def normalized_entropy(probabilities: list[float]) -> float:
    if len(probabilities) <= 1:
        return 0.0
    entropy = -sum(p * math.log(p) for p in probabilities if p > 0.0)
    return entropy / math.log(len(probabilities))


def compute_features(row: dict[str, Any], k: int = 4, tau: float = 0.02) -> dict[str, float]:
    neighbors = list(row.get("retrieved", []) or [])
    if len(neighbors) < k:
        return {"has_k": 0.0, "margin": 0.0, "entropy": 1.0, "tail": 0.0, "overlap": 0.0, "agreement": 0.0}

    top = neighbors[:k]
    scores = sorted((float(item.get("score", 0.0)) for item in top), reverse=True)
    margin = scores[0] - scores[1] if len(scores) > 1 else 0.0
    tail = scores[-1]
    entropy = normalized_entropy(_softmax(scores, tau=tau))

    source_tokens = set(tokenize(str(row.get("src_en", row.get("source", row.get("src", ""))))))
    neighbor_sets: list[set[str]] = []
    overlaps: list[float] = []
    for item in top:
        neighbor_text = str(item.get("en_text", item.get("src_en", item.get("source", item.get("src", "")))))
        tokens = set(tokenize(neighbor_text))
        neighbor_sets.append(tokens)
        overlaps.append(len(source_tokens & tokens) / max(1, len(source_tokens)))

    agreement_values = [
        _jaccard(neighbor_sets[i], neighbor_sets[j])
        for i in range(len(neighbor_sets))
        for j in range(i + 1, len(neighbor_sets))
    ]
    agreement = sum(agreement_values) / max(1, len(agreement_values))
    overlap = sum(overlaps) / max(1, len(overlaps))
    return {
        "has_k": 1.0,
        "margin": margin,
        "entropy": entropy,
        "tail": tail,
        "overlap": overlap,
        "agreement": agreement,
    }


def quantile(values: Iterable[float], q: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("Cannot compute a quantile from an empty collection")
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    if len(ordered) == 1:
        return ordered[0]
    position = q * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def fit_thresholds(rows: Iterable[dict[str, Any]], k: int = 4, tau: float = 0.02, strictness: float = 0.20) -> dict[str, Any]:
    if not 0.0 < strictness < 0.5:
        raise ValueError("strictness must be between 0 and 0.5")
    feature_rows = [compute_features(row, k=k, tau=tau) for row in rows]
    if not feature_rows:
        raise ValueError("No calibration rows were supplied")
    thresholds = {
        "margin": quantile((row["margin"] for row in feature_rows), strictness),
        "entropy": quantile((row["entropy"] for row in feature_rows), 1.0 - strictness),
        "tail": quantile((row["tail"] for row in feature_rows), strictness),
        "overlap": quantile((row["overlap"] for row in feature_rows), strictness),
        "agreement": quantile((row["agreement"] for row in feature_rows), strictness),
    }
    return {
        "version": 1,
        "calibration": "VG-dev global quantiles",
        "k": int(k),
        "tau": float(tau),
        "strictness": float(strictness),
        "q_good": float(strictness),
        "q_bad": float(1.0 - strictness),
        "n_calibration": len(feature_rows),
        "thresholds": thresholds,
    }


def signed_margin(features: dict[str, float], thresholds: dict[str, float]) -> float:
    return min(
        thresholds["entropy"] - features["entropy"],
        features["margin"] - thresholds["margin"],
        features["tail"] - thresholds["tail"],
        features["overlap"] - thresholds["overlap"],
        features["agreement"] - thresholds["agreement"],
    )


def decide(features: dict[str, float], thresholds: dict[str, float]) -> tuple[bool, str, float]:
    eps = 1e-12
    if features.get("has_k", 0.0) < 0.5:
        return False, "few_neighbors", float("-inf")
    checks = [
        (features["entropy"] <= thresholds["entropy"] + eps, "high_entropy"),
        (features["margin"] + eps >= thresholds["margin"], "low_margin"),
        (features["tail"] + eps >= thresholds["tail"], "low_tail"),
        (features["overlap"] + eps >= thresholds["overlap"], "low_overlap"),
        (features["agreement"] + eps >= thresholds["agreement"], "low_agreement"),
    ]
    for passed, reason in checks:
        if not passed:
            return False, reason, signed_margin(features, thresholds)
    return True, "ok", signed_margin(features, thresholds)
