#!/usr/bin/env python3
"""Evaluate three-tier FR predictions and select a candidate on frozen dev only."""

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "style-topiq-r01-training"))

from topiq_data import STYLES, load_rows
from topiq_evaluate import column_correlations, finite, metrics
from topiq_fr_content import ARCHIVE_HASHES, TIERS, read_archive


REFERENCE_FIELDS = ("matched_ref_sha256", "mismatched_ref_sha256", "degraded_ref_png_sha256")
SWAP_TIERS = ("mismatched", "degraded")
PREDICTION_FIELDS = tuple(f"prediction_{style}" for style in STYLES)


def bounded(row, fields):
    values = [float(row[field]) for field in fields]
    if not all(np.isfinite(value) and 0 <= value <= 1 for value in values):
        raise ValueError("Scores must be finite and in [0, 1]")
    return values


def read_predictions(path, ids, pairs):
    raw = path.read_bytes()
    scores = np.empty((len(TIERS), len(ids), len(STYLES)))
    content = np.empty((len(TIERS), len(ids)))
    indexes = {image_id: index for index, image_id in enumerate(ids)}
    seen = set()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    header = reader.fieldnames or []
    required = {"image_id", "tier", "reference_sha256", *PREDICTION_FIELDS}
    if not required.issubset(header) or len(header) != len(set(header)):
        raise ValueError(f"{path}: missing prediction columns or duplicate header")
    has_content = "content_prediction" in header
    for row in reader:
        try:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("Malformed CSV row")
            image_id = row["image_id"]
            index, tier = indexes[image_id], TIERS.index(row["tier"])
            key = tier, index
            if key in seen:
                raise ValueError(f"Duplicate image and tier: {image_id}, {TIERS[tier]}")
            if row["reference_sha256"] != pairs[image_id][REFERENCE_FIELDS[tier]]:
                raise ValueError(f"Reference digest disagrees with frozen pairs for {image_id}, {TIERS[tier]}")
            scores[key] = bounded(row, PREDICTION_FIELDS)
            if has_content:
                content[key] = bounded(row, ("content_prediction",))[0]
            seen.add(key)
        except (ValueError, KeyError) as exc:
            raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
    if len(seen) != len(TIERS) * len(ids):
        raise ValueError(f"{path}: expected all {len(TIERS) * len(ids)} image and tier pairs")
    return scores, content if has_content else None, hashlib.sha256(raw).hexdigest()


def comparison(delta):
    return {
        "comparisons": int(delta.size),
        "wins": int((delta > 0).sum()),
        "ties": int((delta == 0).sum()),
        "strict_win_rate": float((delta > 0).mean()),
        "mean_matched_minus_other": float(delta.mean()),
    }


def scalar_metrics(predictions, labels):
    left, right = predictions.reshape(-1, 1), labels.reshape(-1, 1)
    return {
        "srcc": finite(column_correlations(rankdata(left, axis=0), rankdata(right, axis=0))[0]),
        "plcc": finite(column_correlations(left, right)[0]),
        "rmse": float(np.sqrt(np.mean((left - right)**2))),
    }


def describe(scores, content, archive, style_labels, digest):
    joint = np.maximum(style_labels, 1e-6)**0.6 * np.maximum(archive[0, :, None], 1e-6)**0.4
    result = {
        "predictions_sha256": digest,
        "matched_pure_style": metrics(scores[0], style_labels),
        "matched_joint": metrics(scores[0], joint),
        "reference_sensitivity": {},
    }
    for tier in SWAP_TIERS:
        delta = scores[0] - scores[TIERS.index(tier)]
        result["reference_sensitivity"][tier] = {
            "overall": comparison(delta),
            "per_style": {style: comparison(delta[:, index]) for index, style in enumerate(STYLES)},
        }
    if content is not None:
        result["content_head_against_archived_dinov2_proxy"] = {
            tier: scalar_metrics(content[index], archive[index])
            for index, tier in enumerate(TIERS)
        }
        result["content_head_against_archived_dinov2_proxy"]["all"] = scalar_metrics(content, archive)
        result["content_head_reference_sensitivity"] = {
            tier: comparison(content[0] - content[TIERS.index(tier)]) for tier in SWAP_TIERS
        }
    return result


def paired_intervals(candidate, original, labels, groups, sample_count, seed):
    """Use the same cluster draws for SRCC and both win-rate differences."""
    by_group = defaultdict(list)
    for index, group_id in enumerate(groups):
        by_group[group_id].append(index)
    indexes = [np.asarray(by_group[group_id]) for group_id in sorted(by_group)]

    def macro_rank(predictions, ranked_labels):
        return column_correlations(rankdata(predictions, axis=0), ranked_labels).mean()

    win_differences = {
        tier: ((candidate[0] > candidate[TIERS.index(tier)]).astype(float)
               - (original[0] > original[TIERS.index(tier)]).astype(float))
        for tier in SWAP_TIERS
    }

    def deltas(subset):
        ranked = rankdata(labels[subset], axis=0)
        return [
            macro_rank(candidate[0, subset], ranked) - macro_rank(original[0, subset], ranked),
            *(win_differences[tier][subset].mean() for tier in SWAP_TIERS),
        ]

    rng = np.random.default_rng(seed)
    observed = deltas(np.arange(len(groups)))
    replicates = np.array([
        deltas(np.concatenate([indexes[index] for index in rng.integers(len(indexes), size=len(indexes))]))
        for _ in range(sample_count)
    ])
    results = {}
    names = ("matched_pure_style_macro_srcc", *(f"matched_vs_{tier}_strict_win_rate" for tier in SWAP_TIERS))
    for index, name in enumerate(names):
        values = replicates[:, index]
        valid = values[np.isfinite(values)]
        point = observed[index]
        results[name] = {
            "point": float(point) if np.isfinite(point) else None,
            "interval_95": np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) >= 2 else None,
            "valid_draws": len(valid),
        }
    return results


def eligibility(report):
    srcc = report["delta_vs_original"]["matched_pure_style_macro_srcc"]
    interval = srcc["interval_95"]
    wins = report["reference_sensitivity"]["mismatched"]["overall"]["strict_win_rate"]
    checks = {
        "pure_style_srcc_delta_at_least_minus_0.005": srcc["point"] is not None and srcc["point"] >= -0.005,
        "pure_style_srcc_delta_lower_95_at_least_minus_0.01": interval is not None and interval[0] >= -0.01,
        "matched_vs_mismatched_win_rate_at_least_0.80": wins >= 0.8,
    }
    return {"eligible": all(checks.values()), "checks": checks,
            "failed": [name for name, passed in checks.items() if not passed]}


def evaluate(args):
    splits, audit = load_rows(args.repo, args.ratings, expected_sha256=args.ratings_sha256)
    rows = sorted(splits["dev"], key=lambda row: row["id"])
    ids = [row["id"] for row in rows]
    groups = [row["group"] for row in rows]
    if len(ids) != 429 or len(set(groups)) != 267:
        raise ValueError("Expected 429 frozen development images in 267 source groups")
    pairs, archive, calibration = read_archive(args.repo, rows, len(splits["train"]))
    labels = np.array([row["scores"] for row in rows])
    original, original_content, original_digest = read_predictions(args.original, ids, pairs)
    candidates = {}
    for name, path in args.candidate:
        if name in candidates:
            raise ValueError(f"Duplicate candidate name: {name}")
        predictions, content, digest = read_predictions(Path(path), ids, pairs)
        item = describe(predictions, content, archive, labels, digest)
        item["delta_vs_original"] = paired_intervals(predictions, original, labels, groups, args.samples, args.seed)
        item["selection"] = eligibility(item)
        candidates[name] = item
    eligible = [name for name, item in candidates.items() if item["selection"]["eligible"]]
    eligible.sort(key=lambda name: (
        -candidates[name]["reference_sensitivity"]["degraded"]["overall"]["strict_win_rate"],
        -candidates[name]["matched_pure_style"]["macro"]["srcc"], name,
    ))
    return {
        "split": "dev",
        "n_targets": len(ids),
        "n_source_groups": len(set(groups)),
        "styles": list(STYLES),
        "tiers": list(TIERS),
        "input_sha256": {"dataset": audit["input_sha256"], "archive": ARCHIVE_HASHES},
        "archive_content_calibration": calibration,
        "bootstrap": {"unit": "frozen_source_group", "method": "paired percentile",
                      "samples": args.samples, "seed": args.seed, "contrast": "candidate minus original"},
        "original": describe(original, original_content, archive, labels, original_digest),
        "candidates": candidates,
        "selection": {
            "selected": eligible[0] if eligible else None,
            "eligible_candidates_ranked": eligible,
            "ranking": ["strict matched-vs-degraded win rate descending",
                        "matched pure-style macro SRCC descending", "candidate name ascending"],
        },
        "interpretation": (
            "Strict wins compare the same image and style head under two reference tiers. "
            "A win diagnoses reference sensitivity. The calibrated DINOv2 scores used in joint "
            "labels and content-head comparisons are archival proxies. Any content prediction "
            "in the original CSV is an auxiliary head score; original style predictions remain "
            "uncalibrated. Independent human content retention labels are unavailable."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--ratings", type=Path, required=True)
    parser.add_argument("--ratings-sha256")
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--candidate", nargs=2, metavar=("NAME", "CSV"), action="append", required=True)
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.samples < 2 or args.seed < 0:
        parser.error("Require at least two draws and a nonnegative seed")
    try:
        result = evaluate(args)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
