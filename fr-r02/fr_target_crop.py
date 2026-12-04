#!/usr/bin/env python3
"""Measure FR preference for intact Kodak targets over fixed center crops."""

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from fr_kodak import GRID, RATES, SCORE_FIELDS, SOURCES, STYLES, paired_report, parse_id, read_manifest


CONDITIONS = ("intact", "crop80", "crop50")
CROP_PERCENT = {"crop80": 80, "crop50": 50}


def center_crop(image, percentage):
    from PIL import Image

    width, height = image.size
    crop_width = max(1, (width * percentage + 50) // 100)
    crop_height = max(1, (height * percentage + 50) // 100)
    left, top = (width - crop_width) // 2, (height - crop_height) // 2
    cropped = image.crop((left, top, left + crop_width, top + crop_height))
    return cropped.resize(image.size, Image.Resampling.BICUBIC)


def score(args):
    import torch

    from fr_content import load_base, load_head, predict_batch
    from fr_pairs import pixels, read_image

    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    targets, references = read_manifest(args.input, args.asset_root.resolve(strict=True))
    original = load_base(args.repo, args.base_checkpoint, device, expected_sha256=args.base_sha256)
    head, alpha = load_head(args.content_head, args.base_checkpoint, device)
    references = {source: pixels(read_image(path), 256) for source, path in references.items()}
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=args.output.parent,
                                prefix=".fr-target-crop-", delete=False) as stream:
            temporary = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow(["id", "condition", *SCORE_FIELDS])
            for offset in range(0, len(GRID), args.batch_size):
                keys = GRID[offset:offset + args.batch_size]
                images = [read_image(targets[key]) for key in keys]
                reference = torch.stack([references[source] for source, _, _ in keys]).to(device)
                for condition in CONDITIONS:
                    if condition == "intact":
                        version = images
                    else:
                        version = [center_crop(image, CROP_PERCENT[condition]) for image in images]
                    target = torch.stack([pixels(image, 256) for image in version]).to(device)
                    with torch.inference_mode():
                        result = predict_batch(original, head, target, reference, alpha)
                        scores = torch.cat((result["raw_style"], result["calibrated"]), dim=1).cpu().tolist()
                    for (source, tag, style), values in zip(keys, scores, strict=True):
                        writer.writerow([f"{source}-{tag}/{style}", condition, *values])
        os.link(temporary, args.output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_scores(path):
    raw = path.read_bytes()
    ids = {key: index for index, key in enumerate(GRID)}
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    fields = reader.fieldnames or []
    if len(fields) != len(set(fields)) or not {"id", "condition", *SCORE_FIELDS}.issubset(fields):
        raise ValueError("Invalid Kodak24 crop prediction header")

    scores = np.empty((len(CONDITIONS), len(GRID), 2, len(STYLES)))
    seen = set()
    for row in reader:
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"Malformed row {reader.line_num}")
        key = CONDITIONS.index(row["condition"]), ids[parse_id(row["id"])]
        if key in seen:
            raise ValueError(f"Duplicate target and crop condition on line {reader.line_num}")
        seen.add(key)
        scores[key] = np.array([float(row[name]) for name in SCORE_FIELDS]).reshape(2, len(STYLES))
    if len(seen) != len(CONDITIONS) * len(GRID):
        raise ValueError("Expected complete Kodak24 predictions for all three target variants")
    if not np.all(np.isfinite(scores) & (scores >= 0) & (scores <= 1)):
        raise ValueError("Predictions must be finite and within [0, 1]")
    scores = scores.reshape(len(CONDITIONS), len(SOURCES), len(RATES), len(STYLES), 2, len(STYLES))
    return scores.transpose(0, 4, 1, 2, 3, 5), hashlib.sha256(raw).hexdigest()


def report(args):
    scores, digest = read_scores(args.predictions)
    rng = np.random.default_rng(args.seed)
    sampled = rng.integers(len(SOURCES), size=(args.samples, len(SOURCES)))
    comparisons = {}
    for index, condition in enumerate(CONDITIONS[1:], start=1):
        delta = scores[0] - scores[index]
        diagonal = np.diagonal(delta, axis1=-2, axis2=-1)
        comparisons[condition] = {
            "retained_width_and_height_fraction": CROP_PERCENT[condition] / 100,
            "target_style_head_only": paired_report(diagonal, sampled),
            "all_ten_heads": paired_report(delta, sampled),
            "target_style_head_by_style": {name: paired_report(diagonal[..., index], sampled)
                                           for index, name in enumerate(STYLES)},
            "all_heads_by_prediction_head": {name: paired_report(delta[..., index], sampled)
                                             for index, name in enumerate(STYLES)},
        }
    result = {
        "predictions_sha256": digest,
        "targets": len(GRID),
        "source_groups": len(SOURCES),
        "comparisons": comparisons,
        "bootstrap": {"method": "paired percentile", "unit": "Kodak source", "confidence": .95,
                      "samples": args.samples, "seed": args.seed},
        "protocol": (
            "Within each untouched target image, compare the intact version with two fixed center crops, "
            "both resized to the original resolution with bicubic resampling. Round crop dimensions to "
            "the nearest integer with half rounded up. Both FR models use the identical correct original "
            "source reference throughout. Results are preference for preserving the target field of view "
            "under this controlled intervention."
        ),
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scorer = commands.add_parser("score")
    for name in ("repo", "asset-root", "input", "base-checkpoint", "content-head", "output"):
        scorer.add_argument(f"--{name}", type=Path, required=True)
    scorer.add_argument("--base-sha256", required=True)
    scorer.add_argument("--device", default="cuda")
    scorer.add_argument("--batch-size", type=int, default=4)
    scorer.add_argument("--threads", type=int, default=2)
    reporter = commands.add_parser("report")
    reporter.add_argument("--predictions", type=Path, required=True)
    reporter.add_argument("--output", type=Path, required=True)
    reporter.add_argument("--samples", type=int, default=10000)
    reporter.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()
    try:
        if args.output.exists() or args.output.is_symlink():
            raise ValueError("Output must be a new file")
        if args.command == "score":
            if args.batch_size < 1 or args.threads < 1:
                raise ValueError("Batch size and thread count must be positive")
            score(args)
        else:
            if args.samples < 2 or args.seed < 0:
                raise ValueError("Require at least two draws and a nonnegative seed")
            report(args)
    except (OSError, ValueError, KeyError, csv.Error, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
