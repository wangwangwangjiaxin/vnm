from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Iterable


def load_open_clip(model_name: str, pretrained: str, device: str):
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    tokenizer = open_clip.get_tokenizer(model_name)
    model = model.to(device).eval()
    return model, preprocess, tokenizer


def encode_texts(model, tokenizer, texts: list[str], device: str, batch_size: int = 128):
    import numpy as np
    import torch

    outputs = []
    def autocast_context():
        return torch.autocast(device_type="cuda") if str(device).startswith("cuda") and torch.cuda.is_available() else nullcontext()
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            tokens = tokenizer(texts[start : start + batch_size]).to(device)
            with autocast_context():
                features = model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            outputs.append(features.float().cpu().numpy())
    return np.concatenate(outputs, axis=0) if outputs else np.zeros((0, 0), dtype="float32")


def encode_images(model, preprocess, image_paths: list[str], device: str, batch_size: int = 64):
    import numpy as np
    import torch
    from PIL import Image

    outputs = []
    def autocast_context():
        return torch.autocast(device_type="cuda") if str(device).startswith("cuda") and torch.cuda.is_available() else nullcontext()
    with torch.inference_mode():
        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start : start + batch_size]
            tensors = []
            for path in batch_paths:
                p = Path(path)
                if not p.exists():
                    raise FileNotFoundError(f"Image not found: {p}")
                with Image.open(p) as image:
                    tensors.append(preprocess(image.convert("RGB")))
            pixels = torch.stack(tensors).to(device)
            with autocast_context():
                features = model.encode_image(pixels)
            features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            outputs.append(features.float().cpu().numpy())
    return np.concatenate(outputs, axis=0) if outputs else np.zeros((0, 0), dtype="float32")
