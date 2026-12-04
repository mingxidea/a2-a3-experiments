#!/usr/bin/env python3
"""Score fixed Kodak24 reference tiers and compare the old and selected FR model."""

import argparse
import csv
import hashlib
import io
from itertools import product
import json
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "style-topiq-r01-training"))
from topiq_kodak24_summary import RATES, SOURCES, STYLES, summarize


TIERS = ("matched", "mismatched", "degraded")
GRID = tuple(product(SOURCES, RATES, STYLES))
SCORE_FIELDS = tuple(f"{model}_{style}" for model in ("original", "selected") for style in STYLES)


def parse_id(item_id):
    match = re.fullmatch(r"(kodim\d\d)-(R\d{3})/(.+)", item_id)
    if not match:
        raise ValueError(f"Invalid Kodak24 ID: {item_id}")
    return match.groups()


def secure_path(root, name):
    relative = Path(name)
    path = (root / relative).resolve(strict=True)
    if relative.is_absolute() or not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Invalid asset path: {name}")
    return path


def read_manifest(path, root):
    targets, references = {}, {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, strict=True):
            key = parse_id(row["id"])
            source, _, style = key
            if key in targets or row["style"] != style:
                raise ValueError(f"Duplicate ID or style mismatch: {row['id']}")
            target = secure_path(root, row["image"])
            reference = secure_path(root, row["reference"])
            if reference.stem != source or references.setdefault(source, reference) != reference:
                raise ValueError(f"Inconsistent original reference path for {source}")
            targets[key] = target
    if set(targets) != set(GRID):
        raise ValueError("Expected complete Kodak24 24 × 4 × 10 grid")
    return targets, references


def next_source(source):
    return SOURCES[(SOURCES.index(source) + 1) % len(SOURCES)]


def reference_source(source, tier):
    return next_source(source) if tier == "mismatched" else source


def score(args):
    import torch

    from fr_content import file_sha256, load_base, load_head, predict_batch
    from fr_pairs import degrade, pixels, read_image

    root = args.asset_root.resolve(strict=True)
    targets, reference_paths = read_manifest(args.input, root)
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    model = load_base(args.repo, args.base_checkpoint, device, expected_sha256=args.base_sha256)
    head, alpha = load_head(args.content_head, args.base_checkpoint, device)
    references, reference_digests = {}, {}
    for source in SOURCES:
        original_path = reference_paths[source]
        image = read_image(original_path)
        degraded = degrade(image, source, 0)
        references[source, False] = pixels(image, 256)
        references[source, True] = pixels(degraded, 256)
        reference_digests[source, False] = file_sha256(original_path)
        with io.BytesIO() as stream:
            degraded.save(stream, format="PNG")
            reference_digests[source, True] = hashlib.sha256(stream.getbuffer()).hexdigest()

    staging = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=args.output.parent,
                                prefix=".fr-kodak-", delete=False) as stream:
            staging = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow(["id", "tier", "reference_source", "reference_sha256", *SCORE_FIELDS, "content_prediction"])
            for offset in range(0, len(GRID), args.batch_size):
                keys = GRID[offset:offset + args.batch_size]
                target_tensor = torch.stack([pixels(read_image(targets[key]), 256) for key in keys]).to(device)
                for tier in TIERS:
                    ref_keys = [(reference_source(source, tier), tier == "degraded") for source, _, _ in keys]
                    reference_tensor = torch.stack([references[ref_key] for ref_key in ref_keys]).to(device)
                    with torch.inference_mode():
                        result = predict_batch(model, head, target_tensor, reference_tensor, alpha)
                        scores = torch.cat((result["raw_style"], result["calibrated"],
                                            result["content"][:, None]), dim=1).cpu().tolist()
                    for (source, tag, style), ref_key, values in zip(keys, ref_keys, scores, strict=True):
                        writer.writerow([f"{source}-{tag}/{style}", tier, ref_key[0], reference_digests[ref_key], *values])
        os.link(staging, args.output)
    finally:
        if staging is not None:
            staging.unlink(missing_ok=True)


def read_scores(path):
    raw = path.read_bytes()
    indexes = {key: index for index, key in enumerate(GRID)}
    references, seen = {}, set()
    scores = np.empty((2, len(TIERS), len(GRID), len(STYLES)))
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    required = {"id", "tier", "reference_source", "reference_sha256", *SCORE_FIELDS}
    header = reader.fieldnames or []
    if not required.issubset(header) or len(header) != len(set(header)):
        raise ValueError("Invalid Kodak24 prediction header")
    for row in reader:
        key = parse_id(row["id"])
        source = key[0]
        tier_name = row["tier"]
        tier = TIERS.index(tier_name)
        index = indexes[key]
        ref_source = reference_source(source, tier_name)
        digest = row["reference_sha256"]
        ref_key = ref_source, tier_name == "degraded"
        if (None in row or any(value is None for value in row.values()) or (tier, index) in seen
                or row["reference_source"] != ref_source or not re.fullmatch("[0-9a-f]{64}", digest)
                or references.setdefault(ref_key, digest) != digest):
            raise ValueError(f"Invalid prediction/reference identity on line {reader.line_num}")
        seen.add((tier, index))
        scores[:, tier, index, :] = np.array([float(row[name]) for name in SCORE_FIELDS]).reshape(2, len(STYLES))
    if len(seen) != len(TIERS) * len(GRID):
        raise ValueError("Incomplete Kodak24 predictions")
    if not np.all(np.isfinite(scores) & (scores >= 0) & (scores <= 1)):
        raise ValueError("Predictions must be finite and within [0, 1]")
    if (len({references[source, False] for source in SOURCES}) != len(SOURCES)
            or any(references[source, True] == references[source, False] for source in SOURCES)):
        raise ValueError("Expected distinct matched source PNGs and altered degraded PNGs")
    return scores, hashlib.sha256(raw).hexdigest()


def style_margins(scores):
    values = scores[:, 0].reshape(2, len(SOURCES), len(RATES), len(STYLES), len(STYLES))
    target = np.diagonal(values, axis1=-2, axis2=-1)
    margins = target[:, :, :, None, :] - values
    return margins[..., ~np.eye(len(STYLES), dtype=bool)]


def summarize_margins(values):
    return {"strict_win_rate": float((values > 0).mean()),
            "tie_rate": float((values == 0).mean()),
            "mean_margin": float(values.mean()),
            "observations": int(values.size)}


def paired_report(values, sampled):
    original, selected = values
    wins = (selected > 0).astype(float) - (original > 0).astype(float)
    margins = selected - original

    def interval(delta):
        by_source = delta.reshape(len(SOURCES), -1).mean(axis=1)
        return {"point": float(by_source.mean()),
                "interval_95": np.quantile(by_source[sampled].mean(axis=1), [.025, .975]).tolist()}

    return {"original": summarize_margins(original), "selected": summarize_margins(selected),
            "selected_minus_original": {"strict_win_rate": interval(wins), "mean_margin": interval(margins)}}


def report(args):
    scores, digest = read_scores(args.predictions)
    rng = np.random.default_rng(args.seed)
    sampled = rng.integers(len(SOURCES), size=(args.samples, len(SOURCES)))
    resolution = (2, len(SOURCES), len(RATES), len(STYLES), len(STYLES))
    detail = {}
    for tier_index, tier in enumerate(TIERS[1:], start=1):
        delta = (scores[:, 0] - scores[:, tier_index]).reshape(resolution)
        detail[tier] = {
            "overall_all_heads": paired_report(delta, sampled),
            "matching_style_head_only": paired_report(np.diagonal(delta, axis1=-2, axis2=-1), sampled),
            "by_prediction_head": {style: paired_report(delta[..., index], sampled)
                                   for index, style in enumerate(STYLES)},
        }
    style_selectivity = [
        row for index, model_name in enumerate(("original", "selected"))
        for row in summarize({key: dict(zip(STYLES, map(float, score), strict=True))
                              for key, score in zip(GRID, scores[index, 0], strict=True)}, model_name)
    ]
    result = {
        "predictions_sha256": digest,
        "targets": len(GRID),
        "source_groups": len(SOURCES),
        "settings": {"seed": args.seed, "draws": args.samples, "interval": "paired source-percentile 95%"},
        "matched_style_selectivity": paired_report(style_margins(scores), sampled),
        "matched_style_selectivity_breakdown": style_selectivity,
        "reference_sensitivity": detail,
        "reference_protocol": (
            "Original Kodak image is matched. Wrong reference is the next Kodak source "
            "cyclically at the same nominal rate and target style. A stable variant-zero "
            "degradation of the matched original is fixed per source. Both models see the same pairs. "
            "These comparisons measure preference for reference conditions."
        ),
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    scoring = subparsers.add_parser("score")
    for name in ("repo", "asset-root", "input", "base-checkpoint", "content-head", "output"):
        scoring.add_argument(f"--{name}", type=Path, required=True)
    scoring.add_argument("--base-sha256", required=True)
    scoring.add_argument("--device", default="cuda")
    scoring.add_argument("--batch-size", type=int, default=4)
    scoring.add_argument("--threads", type=int, default=2)
    reporting = subparsers.add_parser("report")
    reporting.add_argument("--predictions", type=Path, required=True)
    reporting.add_argument("--output", type=Path, required=True)
    reporting.add_argument("--samples", type=int, default=10000)
    reporting.add_argument("--seed", type=int, default=20261204)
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
