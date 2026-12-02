"""Offline R2 encoders and content-address checked NPZ caches."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from PIL import Image, ImageOps

from .metrics import normalize

ROOT = Path(__file__).resolve().parents[1]
CSD = ROOT / "work/models/preferences/csd-vit-l/pytorch_model.bin"
CLIP = ROOT / "work/models/preferences/clip-vit-base-patch32"
CACHE_VERSION = "r2-encoder-v1"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def weights_fingerprint(name):
    """SHA256 of the local weight file actually loaded (no network fallback)."""
    if name == "csd":
        return sha256(CSD)
    if name == "clip_b32":
        return sha256(CLIP / "pytorch_model.bin")
    raise ValueError(f"Unknown encoder: {name}")


def load_encoder(name, device):
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_TORCH", "1")
    import torch

    if name == "csd":
        from torchvision import transforms
        from torchvision.transforms import InterpolationMode
        from preference_model.csd.model import load_model

        model = load_model(CSD, device)
        pre = transforms.Compose([
            transforms.Resize(224, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(224), transforms.ToTensor(),
            transforms.Normalize((.48145466, .4578275, .40821073),
                                 (.26862954, .26130258, .27577711)),
        ])
        dimension = 768

        def forward(images):
            return model(torch.stack([pre(im.convert("RGB")) for im in images]).to(device))
    elif name == "clip_b32":
        from transformers import CLIPModel, CLIPProcessor

        # Pin the same .bin whose fingerprint is reported, even if safetensors appears.
        model = CLIPModel.from_pretrained(CLIP, local_files_only=True,
                                          use_safetensors=False).to(device).eval()
        processor = CLIPProcessor.from_pretrained(CLIP, local_files_only=True)
        dimension = model.config.projection_dim

        def forward(images):
            pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
            return model.get_image_features(pixel_values=pixels)
    else:
        raise ValueError(f"Unknown encoder: {name}")

    @torch.inference_mode()
    def encode(images):
        if not images:
            return np.empty((0, dimension), dtype=np.float32)
        return normalize(forward(images).float().cpu().numpy()).astype(np.float32)

    return encode


def encode_paths(paths, name, cache_dir):
    """Ordered paths, file bytes, weights and preprocessing version must all match."""
    paths = [str(Path(p).resolve(strict=True)) for p in paths]
    if not paths:
        raise ValueError("No image paths")
    hashes = np.array([sha256(p) for p in paths])
    fingerprint = weights_fingerprint(name)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"{name}.npz"
    if target.exists():
        try:
            with target.open("rb") as cache_stream, np.load(cache_stream, allow_pickle=False) as cached:
                f = cached["features"]
                if (np.array_equal(cached["paths"], paths)
                        and np.array_equal(cached["image_sha256"], hashes)
                        and cached["encoder_fingerprint"].item() == fingerprint
                        and cached["version"].item() == CACHE_VERSION
                        and f.ndim == 2 and f.shape[0] == len(paths)
                        and np.isfinite(f).all()
                        and np.allclose(np.linalg.norm(f, axis=1), 1, atol=1e-5)):
                    return f.copy()
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            pass  # Invalid cache is recomputed; image/weight errors still propagate.

    import torch
    encoder = load_encoder(name, "cuda" if torch.cuda.is_available() else "cpu")
    batches = []
    for start in range(0, len(paths), 16):
        images = []
        for path in paths[start:start + 16]:
            with Image.open(path) as im:
                images.append(ImageOps.exif_transpose(im).convert("RGB"))
        batches.append(encoder(images))
    features = normalize(np.concatenate(batches)).astype(np.float32)
    if not np.isfinite(features).all() or np.any(np.linalg.norm(features, axis=1) < .99):
        raise ValueError("Encoder returned invalid or zero features")
    np.savez_compressed(target, paths=np.array(paths), image_sha256=hashes,
                        encoder_fingerprint=fingerprint, version=CACHE_VERSION,
                        features=features)
    return features
