from __future__ import annotations

from pathlib import Path
from typing import Any


def resolve_checkpoint(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_file():
        return candidate
    common = [candidate / "checkpoints" / "model.ckpt", candidate / "checkpoints" / "model.local.ckpt"]
    for item in common:
        if item.exists():
            return item
    checkpoints = sorted(candidate.rglob("*.ckpt")) if candidate.exists() else []
    if checkpoints:
        return checkpoints[0]
    raise FileNotFoundError(f"No COMET checkpoint found under {candidate}")


def load_model(checkpoint: str | Path):
    try:
        from comet import load_from_checkpoint
    except ImportError:
        from comet.models import load_from_checkpoint  # type: ignore
    model = load_from_checkpoint(str(resolve_checkpoint(checkpoint)))
    model.eval()
    return model


def extract_scores(prediction: Any) -> list[float]:
    if hasattr(prediction, "scores"):
        return [float(value) for value in prediction.scores]
    if isinstance(prediction, dict):
        for key in ("scores", "seg_scores"):
            if key in prediction:
                return [float(value) for value in prediction[key]]
    if isinstance(prediction, tuple) and prediction:
        return [float(value) for value in prediction[0]]
    raise TypeError(f"Unsupported COMET prediction type: {type(prediction)}")


def score(model, sources: list[str], translations: list[str], batch_size: int = 16, use_gpu: bool = False) -> list[float]:
    import torch

    samples = [{"src": source, "mt": translation} for source, translation in zip(sources, translations)]
    if use_gpu and torch.cuda.is_available():
        try:
            prediction = model.predict(samples, batch_size=batch_size, gpus=1, progress_bar=True)
        except TypeError:
            prediction = model.predict(samples, batch_size=batch_size, accelerator="gpu", devices=1)
    else:
        try:
            prediction = model.predict(samples, batch_size=batch_size, gpus=0, progress_bar=True)
        except TypeError:
            prediction = model.predict(samples, batch_size=batch_size, accelerator="cpu", devices=1)
    return extract_scores(prediction)
