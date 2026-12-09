"""Recompute native-RGB Kodak full-reference scores and compare against archived observations."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.stats import rankdata

TAGS = "R_text R005 R0075 R010 R015 R020 R035 R055 R080 R120 R160 R220".split()
STYLES = "Vector Pop_Art LEGO Line Poly Origami Oil_Painting 3D_Chibi Rick_Morty Ghibli".split()
SOURCES = [f"kodim{i:02}" for i in range(1, 25)]
METRICS = ("psnr_db", "ssim", "ms_ssim", "dists")
KEY = ("source", "style", "tag")
LEGACY_TAGS = ("R020", "R055", "R120", "R160")
PIXELS = 393216


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", newline="", delete=False) as f:
        f.write(content)
    os.replace(f.name, path)


def write_rows(path, rows):
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, f.getvalue())


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def pixels(a, b):
    """Same 11x11 Gaussian population moments, valid crop and RGB averaging as archived skimage."""
    if a.shape != b.shape or a.shape[0] * a.shape[1] != PIXELS:
        raise ValueError(f"Expected matching native Kodak shapes, got {a.shape} and {b.shape}")
    a, b = a.astype(np.float64), b.astype(np.float64)
    mse = np.square(a - b).mean()
    def blur(x):
        return gaussian_filter(x, sigma=(1.5, 1.5, 0), truncate=3.5)
    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a*a) - ma*ma, blur(b*b) - mb*mb, blur(a*b) - ma*mb
    c1, c2 = (0.01 * 255)**2, (0.03 * 255)**2
    ssim = ((2*ma*mb+c1)*(2*cov+c2)) / ((ma*ma+mb*mb+c1)*(va+vb+c2))
    return {"psnr_db": 10 * math.log10(255**2 / mse) if mse else math.inf,
            "ssim": float(ssim[5:-5, 5:-5, :].mean())}


class FullReference:
    def __init__(self, device="cpu", torch_hub=None, include_rgb_ms=False):
        import torch
        import pyiqa
        if torch_hub:
            torch.hub.set_dir(str(torch_hub))
        checkpoints = Path(torch.hub.get_dir()) / "checkpoints"
        dists_path = checkpoints / "DISTS_weights-f5e65c96.pth"
        self.weights = {}
        for path in (dists_path, checkpoints / "vgg16-397923af.pth"):
            sha = digest(path)
            if not sha.startswith(path.stem.rsplit("-", 1)[1]):
                raise ValueError(f"Checkpoint hash mismatch: {path}")
            self.weights[path.name] = sha
        self.ms = pyiqa.create_metric("ms_ssim", device=device)
        self.ms_rgb = pyiqa.create_metric("ms_ssim", device=device, test_y_channel=False) if include_rgb_ms else None
        self.dists = pyiqa.create_metric("dists", pretrained_model_path=str(dists_path), device=device)
        self.device = device

    def score(self, image, reference):
        import torch
        a, b = rgb(image), rgb(reference)
        result = pixels(a, b)
        with torch.inference_mode():
            x, y = [torch.from_numpy(arr.copy()).permute(2, 0, 1)[None].to(self.device).float()/255
                    for arr in (a, b)]
            result.update(ms_ssim=self.ms(x, y).item(), dists=self.dists(x, y).item())
            if self.ms_rgb is not None:
                result["ms_ssim_rgb"] = self.ms_rgb(x, y).item()
        if not all(math.isfinite(v) for v in result.values()):
            raise ValueError(f"Non-finite score for {image}")
        return result


def validate_grid(rows, tags):
    keys = [tuple(r[k] for k in KEY) for r in rows]
    expected = set(itertools.product(SOURCES, STYLES, tags))
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError(f"Grid mismatch ({len(keys)} rows, {len(expected - set(keys))} missing)")


def audit(rows, metrics):
    index = {tuple(r[k] for k in KEY): r for r in rows}
    rng = np.random.default_rng(20261208)
    sampled = rng.integers(len(SOURCES), size=(10000, len(SOURCES)))
    def interval(v):
        v = np.asarray(v, dtype=float).mean(axis=1)
        lo, hi = np.percentile(v[sampled].mean(axis=1), [2.5, 97.5])
        return dict(mean=float(v.mean()), ci95=[float(lo), float(hi)])
    def cube(field):
        return np.asarray([[[float(index[s, st, t][field]) for t in TAGS] for st in STYLES]
                           for s in SOURCES])
    bpp = cube("installed_bpp")
    if np.any(np.diff(bpp, axis=-1) <= 0):
        raise ValueError("Measured bpp ordering inconsistent with tag sequence")
    summary = {}
    for metric in metrics:
        a = cube(metric)
        summary[metric] = out = {"by_tag": {}, "paired": {}, "spearman_by_source_style": {}}
        for j, t in enumerate(TAGS):
            out["by_tag"][t] = interval(a[..., j])
        pair_wins = []
        for lo, hi in itertools.combinations(TAGS, 2):
            diff = a[..., TAGS.index(hi)] - a[..., TAGS.index(lo)]
            wins = (diff < 0) if metric == "dists" else (diff > 0)
            pair_wins.append(wins)
            out["paired"][f"{lo}_to_{hi}"] = {"delta": interval(diff), "win_rate": interval(wins)}
        out["all_pairs_win_rate"] = interval(np.mean(pair_wins, axis=0))
        adj = np.diff(a, axis=-1)
        out["all_adjacent_win_rate"] = interval(((adj < 0) if metric == "dists" else (adj > 0)).mean(axis=-1))
        for i, s in enumerate(SOURCES):
            for j, st in enumerate(STYLES):
                y = rankdata(a[i,j])
                rho = float(np.corrcoef(rankdata(bpp[i,j]), y)[0,1]) if y.max() > y.min() else None
                out["spearman_by_source_style"][f"{s}/{st}"] = rho
    return {"bootstrap_draws": len(sampled), "seed": 20261208, "bootstrap_unit": "source",
            "ties": "ties do not count as wins; constant series have undefined rho",
            "n_images": len(rows), "metrics": summary}


def run(args):
    rows = read(args.manifest)
    validate_grid(rows, TAGS)
    legacy_rows = [r for r in read(args.legacy) if r["tag"] in LEGACY_TAGS]
    validate_grid(legacy_rows, LEGACY_TAGS)
    legacy = {tuple(r[k] for k in KEY): r for r in legacy_rows}
    metrics = METRICS[:2] if args.pixels_only else METRICS
    model = None if args.pixels_only else FullReference(args.device, args.torch_hub, include_rgb_ms=True)
    limits = {"psnr_db": 1e-6, "ssim": 1e-6, "ms_ssim": 1e-5, "dists": 1e-4}
    errors = dict.fromkeys(metrics, 0.)
    @lru_cache(maxsize=128)
    def checked(path, expected):
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"Image digest mismatch at {path}")
        return path
    roots = tuple(p.resolve() for p in args.asset_root)
    def score_row(row):
        paths = []
        for field in ["image", "reference"]:
            path = (roots[0] / row[field]).resolve()
            if not any(path.is_relative_to(root) for root in roots):
                raise ValueError(f"Image path outside authorized roots: {path}")
            paths.append(checked(path, row[field + "_sha256"]))
        scores = model.score(*paths) if model else pixels(*(rgb(p) for p in paths))
        if not all(math.isfinite(v) for v in scores.values()):
            raise ValueError(f"Non-finite score: {paths}")
        return scores

    results = []
    pool_context = ThreadPoolExecutor(max_workers=args.pixel_workers) if args.pixels_only else nullcontext()
    with pool_context as pool:
        rows.sort(key=lambda r: r["tag"] not in LEGACY_TAGS)
        scored = pool.map(score_row, rows) if pool else map(score_row, rows)
        for row, scores in zip(rows, scored):
            key = tuple(row[k] for k in KEY)
            if key in legacy:
                old = legacy[key]
                if any(old[f] != row[f] for f in ("reference_sha256", "image_sha256")):
                    raise ValueError(f"Legacy source or render mismatch: {key}")
                for metric in metrics:
                    error = abs(scores[metric] - float(old[metric]))
                    errors[metric] = max(errors[metric], error)
                    if error > limits[metric]:
                        raise ValueError(f"Legacy {metric} error at {key}: {error} > {limits[metric]}")
            result = dict(row)
            for mode in ("installed", "first_use"):
                count = int(row[mode + "_bytes"])
                if count < 0:
                    raise ValueError(f"Negative byte count: {key}")
                measured = count * 8 / PIXELS
                if mode + "_bpp" in row and abs(float(row[mode + "_bpp"]) - measured) > 1e-12:
                    raise ValueError(f"Byte-count mismatch: {key}")
                result[mode + "_bpp"] = measured
            results.append({**result, **scores})
            if len(results) % 100 == 0:
                print(f"scored {len(results)}/{len(rows)}", flush=True)
    name = "baseline_12rate_pixels" if args.pixels_only else "baseline_12rate_fr_full"
    summary = audit(results, metrics if args.pixels_only else (*metrics, "ms_ssim_rgb"))
    passed = all(errors[k] <= limits[k] for k in metrics)
    summary.update(legacy_rows=len(legacy), legacy_max_abs_error=errors, legacy_tolerance=limits,
                   legacy_passed=passed, manifest_sha256=digest(args.manifest),
                   legacy_sha256=digest(args.legacy), weights_sha256=model.weights if model else {},
                   python=sys.version, device=args.device if model else "cpu")
    packages = ["numpy", "scipy", "Pillow"]
    if model:
        packages.extend(["torch", "pyiqa", "transformers", "timm"])
        summary["ms_ssim"] = "pyiqa ms_ssim, test_y_channel=True (historical YIQ luminance)"
        summary["ms_ssim_rgb"] = "pyiqa ms_ssim, test_y_channel=False (RGB)"
    summary["versions"] = {k: version(k) for k in packages}
    out = args.output_dir
    audit_name = "baseline_12rate_pixels_audit.json" if args.pixels_only else "baseline_12rate_audit.json"
    atomic(out / audit_name, json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if not passed:
        raise ValueError(f"Legacy comparison failed: {errors}. See {audit_name}")
    write_rows(out / (name + ".csv"), results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--legacy", required=True, type=Path)
    p.add_argument("--asset-root", type=Path, required=True, nargs="+",
                   help="Allowed roots. Relative input paths resolve against the first.")
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--torch-hub", type=Path)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    p.add_argument("--pixel-workers", type=int, default=6, help="Thread count for pixel-only CPU scoring")
    p.add_argument("--pixels-only", action="store_true", help="Measure PSNR and SSIM only")
    run(p.parse_args())
