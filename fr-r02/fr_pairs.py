"""Frozen Omni train/dev reference tiers for FR R02.

Call load_pairs with the split rows returned by topiq_data.load_rows, then call
FRPairs.verify before constructing data loaders. Each item contains one target
and three references in TIERS order. Image tensors are RGB float32 in [0, 1].
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import random
import re

TIERS = ("matched", "mismatched", "degraded")
SPLIT_COUNTS = {"train": 1529, "dev": 429}
ARCHIVE_ROOT = Path(__file__).resolve().with_name("archive")
ARCHIVE_SHA256 = {
    "train_pairs.csv": "5f2f330f3f17b008acef3b6180db3582f991cf8c4542502d89cbf20f1eb41ac3",
    "dev_pairs.csv": "cab3686bf13830ea58a5356ff5d1a8471b1b1e0febd2d7d37faf44723ccc213e",
    "content_calibration.json": "6c2213e774f15460fcc18c0a413a71b7d369832dcbc1aba315869bb747cc15bc",
}
ARCHIVE_SEED = 20261120


@dataclass(frozen=True)
class PairRecord:
    id: str
    group: str
    target_path: str
    target_sha256: str
    matched_path: str
    matched_sha256: str
    mismatched_path: str
    mismatched_sha256: str
    mismatched_id: str
    degraded_variant: int
    degraded_png_sha256: str
    content: tuple[float, float, float]
    style: tuple[float, ...]


def archive_bytes(archive, name):
    raw = (archive / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != ARCHIVE_SHA256[name]:
        raise ValueError(f"{name} differs from pinned commit 8996816")
    return raw


def load_pairs(rows_by_split, archive_dir=ARCHIVE_ROOT):
    """Join exact frozen train/dev IDs with their archived per-tier targets."""
    if set(rows_by_split) != SPLIT_COUNTS.keys():
        raise ValueError("FR R02 accepts exactly train and dev")
    archive = Path(archive_dir)
    calibration = json.loads(archive_bytes(archive, "content_calibration.json"))
    if calibration["calibration_split"] != "train_only" or calibration["n"] != SPLIT_COUNTS["train"]:
        raise ValueError("Expected train-only archived content calibration")
    shift = calibration["negative_shift"]
    attempts = calibration["degraded_max_seeded_attempts"]
    result = {}
    for split, count in SPLIT_COUNTS.items():
        rows = rows_by_split[split]
        ordered = sorted(rows, key=lambda row: (row["group"], row["id"]))
        pairs_raw = archive_bytes(archive, f"{split}_pairs.csv")
        pairs = list(csv.DictReader(io.StringIO(pairs_raw.decode("utf-8-sig"), newline="")))
        by_id = {pair["id"]: pair for pair in pairs}
        if (len(pairs) != count or len(rows) != count or len(by_id) != count
                or by_id.keys() != {row["id"] for row in rows}
                or any(row["training_split"] != split for row in rows)):
            raise ValueError(f"Archived pair IDs must exactly cover pinned {split}")
        joined = {}
        for row, wrong in zip(ordered, ordered[shift:] + ordered[:shift]):
            pair = by_id[row["id"]]
            expected = {
                "group": row["group"],
                "target_sha256": row["target_sha256"],
                "matched_ref_sha256": row["reference_sha256"],
                "mismatched_ref_id": wrong["id"],
                "mismatched_ref_group": wrong["group"],
                "mismatched_ref_sha256": wrong["reference_sha256"],
            }
            variant = int(pair["variant"])
            degraded_sha = pair["degraded_ref_png_sha256"]
            content = tuple(float(pair[f"{tier}_c"]) for tier in TIERS)
            style = tuple(row["scores"])
            if (any(pair[key] != value for key, value in expected.items())
                    or wrong["group"] == row["group"]
                    or wrong["reference_sha256"] in {row["target_sha256"], row["reference_sha256"]}
                    or not 0 <= variant < attempts or not re.fullmatch(r"[0-9a-f]{64}", degraded_sha)
                    or len(style) != 10 or not all(math.isfinite(x) and 0 <= x <= 1 for x in (*content, *style))):
                raise ValueError(f"Invalid archived tiers for {split} ID {row['id']}")
            joined[row["id"]] = PairRecord(
                row["id"], row["group"], row["target_path"], row["target_sha256"],
                row["reference_path"], row["reference_sha256"], wrong["reference_path"],
                wrong["reference_sha256"], wrong["id"], variant, degraded_sha, content, style,
            )
        result[split] = [joined[row["id"]] for row in rows]
    return result


def read_image(path):
    from PIL import Image, ImageOps

    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def degrade(image, item_id, variant):
    """Reproduce pinned joint_data.py distortion, including RNG call order."""
    from PIL import Image, ImageOps

    seed = int(hashlib.sha256(f"{ARCHIVE_SEED}/{item_id}/{variant}".encode()).hexdigest()[:16], 16)
    rng = random.Random(seed)
    width, height = image.size
    method = (int(hashlib.sha256(item_id.encode()).hexdigest()[:8], 16) + variant) % 3
    bicubic = Image.Resampling.BICUBIC
    if method == 0:
        scale = rng.uniform(.08, .18)
        return image.resize((round(width * scale), round(height * scale)), bicubic).resize(image.size, bicubic)
    if method == 1:
        fraction = rng.uniform(.35, .55) ** .5
        crop_width, crop_height = round(width * fraction), round(height * fraction)
        left = rng.choice([0, width - crop_width])
        top = rng.choice([0, height - crop_height])
        return image.crop((left, top, left + crop_width, top + crop_height)).resize(image.size, bicubic)
    offset_x = rng.uniform(.18, .45) * width * rng.choice((-1, 1))
    offset_y = rng.uniform(.12, .35) * height * rng.choice((-1, 1))
    affine = (1, rng.uniform(-.18, .18), offset_x, rng.uniform(-.18, .18), 1, offset_y)
    return ImageOps.mirror(image).transform(
        image.size, Image.Transform.AFFINE, affine, bicubic, fillcolor=(127, 127, 127),
    )


def encode_degraded(image, record):
    from PIL import Image, __version__ as pillow_version

    with io.BytesIO() as stream:
        image.save(stream, format="PNG")
        png = stream.getvalue()
    digest = hashlib.sha256(png).hexdigest()
    if digest != record.degraded_png_sha256:
        raise ValueError(
            f"Archived degraded PNG SHA-256 mismatch for {record.id} variant {record.degraded_variant}: "
            f"expected {record.degraded_png_sha256}, got {digest}; Pillow {pillow_version}, "
            f"PNG zlib {getattr(Image.core, 'zlib_version', 'unknown')}"
        )

    return png


def check_degraded(image, record):
    encode_degraded(image, record)


def check_png(path, expected):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"PNG SHA-256 mismatch for {path}: expected {expected}, got {digest}")


def pixels(image, size):
    import numpy as np
    from PIL import Image
    import torch

    image = image.resize((size, size), Image.Resampling.BICUBIC)
    array = np.array(image, dtype=np.float32, copy=True) / 255.
    return torch.from_numpy(array).permute(2, 0, 1)


class FRPairs:
    """One target and all three archived references per dataset item."""

    def __init__(self, records, asset_root, size=256, *, degraded_cache=None):
        if size < 1 or not records:
            raise ValueError("FRPairs requires nonempty records and positive image size")
        self.records = tuple(records)
        self.size = size
        root = Path(asset_root).resolve(strict=True)
        self.assets = {}
        for record in self.records:
            for relative, digest in (
                (record.target_path, record.target_sha256),
                (record.matched_path, record.matched_sha256),
                (record.mismatched_path, record.mismatched_sha256),
            ):
                path = (root / relative).resolve()
                if not path.is_relative_to(root):
                    raise ValueError(f"Image path leaves asset root for {record.id}")
                if self.assets.setdefault(relative, (path, digest)) != (path, digest):
                    raise ValueError(f"Conflicting archived digest for {relative}")
        cache = degraded_cache if degraded_cache is not None else os.environ.get("FR_R02_DEGRADED_CACHE")
        self.degraded_cache = Path(cache).resolve() if cache else None
        self.verified = False

    def cached_path(self, record):
        return self.degraded_cache / f"{record.degraded_png_sha256}.png"

    def materialize_degraded(self, workers=4):
        """Restore exact archived PNGs into the configured SHA-addressed cache."""
        if self.degraded_cache is None:
            raise ValueError("Pass a degraded_cache directory to materialize archived PNGs")
        self.degraded_cache.mkdir(parents=True, exist_ok=True)

        def write(record):
            destination = self.cached_path(record)
            if destination.exists():
                check_png(destination, record.degraded_png_sha256)
                return
            original, expected = self.assets[record.matched_path]
            check_png(original, expected)
            degraded = degrade(read_image(original), record.id, record.degraded_variant)
            png = encode_degraded(degraded, record)
            with NamedTemporaryFile(dir=self.degraded_cache, suffix=".part", delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    stream.write(png)
                    stream.close()
                    temporary.replace(destination)
                finally:
                    temporary.unlink(missing_ok=True)
            check_png(destination, record.degraded_png_sha256)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(write, self.records):
                pass
        return len({record.degraded_png_sha256 for record in self.records})

    def __len__(self):
        return len(self.records)

    def verify(self, workers=4):
        """Verify source PNGs and every archived degraded PNG, cached or regenerated."""
        self.verified = False

        def verify_originals(item):
            path, expected = item
            check_png(path, expected)

        def verify_degradation(record):
            if self.degraded_cache is not None:
                check_png(self.cached_path(record), record.degraded_png_sha256)
                return
            original = read_image(self.assets[record.matched_path][0])
            degraded = degrade(original, record.id, record.degraded_variant)
            check_degraded(degraded, record)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(verify_originals, self.assets.values()):
                pass
            for _ in pool.map(verify_degradation, self.records):
                pass
        self.verified = True
        return {"original_images": len(self.assets), "degraded_pngs": len(self.records),
                "pairs": len(self.records) * len(TIERS)}

    def __getitem__(self, index):
        import torch

        if not self.verified:
            raise RuntimeError("Call FRPairs.verify() before loading image tensors")
        record = self.records[index]
        target = read_image(self.assets[record.target_path][0])
        matched = read_image(self.assets[record.matched_path][0])
        mismatched = read_image(self.assets[record.mismatched_path][0])
        if self.degraded_cache is None:
            degraded = degrade(matched, record.id, record.degraded_variant)
        else:
            degraded = read_image(self.cached_path(record))
        return {
            "id": record.id,
            "group": record.group,
            "target": pixels(target, self.size),
            "references": torch.stack([pixels(img, self.size) for img in (matched, mismatched, degraded)]),
            "content": torch.tensor(record.content, dtype=torch.float32),
            "style": torch.tensor(record.style, dtype=torch.float32),
        }
