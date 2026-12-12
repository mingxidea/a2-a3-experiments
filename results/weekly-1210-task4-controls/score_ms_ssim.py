"""Recompute PyIQA's five-scale Kodak MS-SSIM with the stable SciPy CPU backend."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import __version__ as scipy_version
from scipy.ndimage import gaussian_filter


def read(path, y):
    with Image.open(path) as image:
        rgb = np.array(image.convert("RGB"), dtype=np.float32)
    if not y:
        return rgb.astype(np.float64)
    y = (rgb / np.float32(255)) @ np.array([.299, .587, .114], dtype=np.float32)
    return np.rint(y * np.float32(255)).astype(np.float64)[..., None]


def ms(a, b):
    # Kodak dimensions 512 and 768 remain even for every inter-scale pooling step.
    if a.shape != b.shape or set(a.shape[:2]) != {512, 768}:
        raise ValueError("Expected matching Kodak dimensions")
    weights = np.array([.0448, .2856, .3001, .2363, .1333], dtype=np.float32).astype(np.float64)
    factors = []
    c1, c2 = (.01 * 255)**2, (.03 * 255)**2

    def gaussian(x):
        return gaussian_filter(x, (1.5, 1.5, 0), radius=(5, 5, 0))[5:-5, 5:-5]

    for level in range(5):
        ma, mb = gaussian(a), gaussian(b)
        va, vb = gaussian(a*a) - ma*ma, gaussian(b*b) - mb*mb
        covariance = gaussian(a*b) - ma*mb
        contrast = np.maximum((2*covariance + c2)/(va + vb + c2), 0)
        if level == 4:
            factors.append(((2*ma*mb + c1)/(ma*ma + mb*mb + c1)*contrast).mean())
            break
        factors.append(contrast.mean())
        a, b = (x.reshape(x.shape[0]//2, 2, x.shape[1]//2, 2, x.shape[2]).mean(axis=(1, 3))
                for x in (a, b))
    return float(np.prod(np.power(factors, weights)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--pyiqa-cache", type=Path)
    args = parser.parse_args()
    with args.input.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    args.cache.mkdir(parents=True, exist_ok=True)
    diffs = {}
    for y, key in ((True, "ms_ssim"), (False, "ms_ssim_rgb")):
        scores = {}
        for row in rows:
            paths = [Path(row[name]) for name in ("image", "reference")]
            hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
            if hashes != [row[name + "_sha256"] for name in ("image", "reference")]:
                raise ValueError(f"Invalid hash: {row['id']}")
            scores["/".join(hashes)] = {key: ms(*(read(path, y) for path in paths))}
        previous = args.pyiqa_cache / f"{key}.json" if args.pyiqa_cache else None
        if previous and previous.is_file():
            cached = json.loads(previous.read_bytes())
            differences = [abs(scores[k][key] - v[key]) for k, v in cached.items() if k in scores]
            diffs[key] = dict(rows=len(differences), max_abs=max(differences, default=0))
            if differences and max(differences) > 2e-5:
                raise RuntimeError(f"Fallback mismatch versus frozen PyIQA ({key}): {diffs[key]}")
        (args.cache / f"{key}.json").write_text(json.dumps(scores), encoding="utf-8")
    (args.cache / "scipy_ms_ssim.receipt.json").write_text(json.dumps(dict(
        method="PyIQA MS-SSIM formula via SciPy", scipy=scipy_version, numpy=np.__version__,
        input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(), pid=os.getpid(),
        rows=len(rows), frozen_backend_checks=diffs), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
