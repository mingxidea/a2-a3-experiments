"""Injectable style scoring; no model loading or network access."""

import numpy as np
from PIL import Image

from .vaa_bridge import load_personas, load_style_bank, _prototypes


class StyleScorer:
    def __init__(self, encoder, style_bank_path, personas_path):
        if not callable(encoder):
            raise ValueError("encoder: expected a callable")
        self.encoder = encoder
        self.style_bank = load_style_bank(style_bank_path)
        self.personas = load_personas(personas_path, self.style_bank)
        values = _prototypes(self.style_bank, style_bank_path).astype(np.float64)
        values /= np.linalg.norm(values, axis=1, keepdims=True)
        self.prototypes = values[[s["prototype_index"] for s in self.style_bank["styles"]]]
        self.users = {u["id"]: u for u in self.personas["users"]}

    def style_scores(self, paths):
        """Return N x K cosine similarities, in styles-list column order."""
        paths = list(paths)
        if not paths:
            return np.empty((0, len(self.prototypes)), dtype=np.float64)
        images = []
        try:
            for path in paths:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            features = np.asarray(self.encoder(images), dtype=np.float64)
        finally:
            for image in images:
                image.close()
        expected = (len(paths), self.prototypes.shape[1])
        if features.shape != expected or not np.isfinite(features).all():
            raise ValueError(f"encoder: expected finite features of shape {expected}, got {features.shape}")
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("encoder: zero feature vectors have undefined cosine similarity")
        return (features / norms) @ self.prototypes.T

    def preference(self, paths, user_id):
        """占位实现：风格余弦分数的加权平均，后续替换为训练出的评分头。"""
        if user_id not in self.users:
            raise ValueError(f"user_id: unknown user {user_id!r}")
        weights = np.array([self.users[user_id]["weights"].get(s["id"], 0)
                            for s in self.style_bank["styles"]], dtype=np.float64)
        return self.style_scores(paths) @ weights / np.abs(weights).sum()
