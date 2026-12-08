"""Shared checked paths and frozen A4 DINO operations used by both A5 entry points."""
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

STYLES = ("Vector", "Pop_Art", "LEGO", "Line", "Poly", "Origami", "Oil_Painting", "3D_Chibi", "Rick_Morty", "Ghibli")
METRICS = ("dino_cls", "dino_patch4x4_mean", "dino_patch_p20", "dino_mix")
FREEZE_SHA = "727c4a9a918f1b50a94b607f90c21d0d43302b8ef02d8289d7bacab77ce3e5a7"
NR_SHA = "ed434f0fe1d28ed260f9eedb78c5a23e0184b2996571430fedb179a98d9e431b"
KONIQ_SHA = "9a73138beb3748dd6a83365610ac88fa1cd53225342c77fc9ed44a3be461354c"
FEATURE_SHA = "e311c732d41e3871ce94ffa96ee0f3bebeea2c1d3555b9bfebdd82a7d30d4f01"
DINO_SHA = {"config.json": "f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70",
            "model.safetensors": "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841",
            "preprocessor_config.json": "14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828",
            "REVISION": "41584b74f6dc492e92b9a230064ea79846b890aa8e748e2c0bcc6a281d3d4321"}

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def check(path, expected):
    if sha(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return path

def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def save(path, rows):
    path = Path(path)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)

def setup(config, device):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_TF="0")
    p = {k: Path(v) for k,v in json.loads(Path(config).read_text(encoding="utf-8")).items()}
    sys.path[:0] = list(map(str,[p["base"]/ "phase1-topiq-r03", p["base"]/ "phase0-audit", p["final"]/ "kodak-final",
                                 p["model_repo"], p["crop"].parent, p["model_repo"].parent / "style-topiq-r01-training"]))
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return p

class Dino:
    def __init__(self,p,device):
        check(p["base"]/ "phase1-topiq-r03/fr_r03_features.py", FEATURE_SHA)
        from fr_r03_features import load_teacher, teacher_embeddings, teacher_pair
        self.processor, self.model, self.hashes = load_teacher(p["teacher"], {"dinov2_sha256":DINO_SHA}, device)
        self.model.float()
        self.embed = teacher_embeddings
        self.pair = teacher_pair
        self.device = device

    def features(self, images):
        pixels = self.processor(images=images,return_tensors="pt")["pixel_values"]
        if pixels.dtype != torch.float32 or tuple(pixels.shape[1:]) != (3,224,224):
            raise ValueError("Unexpected DINO processor geometry or type")
        return self.embed(self.model,pixels.to(self.device))

def image(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")

def image_paths(row,p):
    rel=Path(row["image"])
    if row["asset_set"]=="original":
        target=p["old"] / rel.relative_to("results/A3/kodak24-new10/assets")
    else:
        target=p["new"] / rel
    return target, p["new"] / "results/reference" / (row["source"]+".png")

def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config",type=Path,default=Path(__file__).with_name("cloud_paths.json"))
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size",type=int,default=12)
    return parser

