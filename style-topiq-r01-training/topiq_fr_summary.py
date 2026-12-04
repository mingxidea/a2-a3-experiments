#!/usr/bin/env python3
"""Summarize FR outputs and archived reference diagnostics on frozen dev."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from topiq_data import STYLES, load_rows
from topiq_evaluate import metrics, prediction_matrix, run_metadata
from topiq_fr_content import ARCHIVE_HASHES, TIERS, read_archive, reference_diagnostics


def joint_labels(style, content):
    # Frozen joint_data.label_joint, broadcast over the ten style heads.
    return np.maximum(style, 1e-6)**0.6 * np.maximum(content[:, None], 1e-6)**0.4


def compare_references(matched, mismatched):
    delta = matched - mismatched
    return {
        "n_comparisons": delta.size,
        "mean_matched_minus_mismatched": float(delta.mean()),
        "mean_abs_prediction_change": float(np.abs(delta).mean()),
        "matched_win_rate": float(np.mean(delta > 0)),
        "tie_rate": float(np.mean(delta == 0)),
    }


def evaluate(args):
    splits, audit = load_rows(args.repo, args.ratings, expected_sha256=args.ratings_sha256)
    rows = sorted(splits["dev"], key=lambda row: row["id"])
    if len(rows) != 429:
        raise ValueError("Expected the frozen 429-image development split")
    ids = [row["id"] for row in rows]
    pairs, content, calibration = read_archive(args.repo, rows, len(splits["train"]))
    report = {
        "split": "dev",
        "n_targets": len(rows),
        "styles": list(STYLES),
        "input_sha256": {"dataset": audit["input_sha256"], "archive": ARCHIVE_HASHES},
        "label_definitions": {
            "pure_style": "R01 weighted preferences mapped from [1, 10] to [0, 1]",
            "joint": "max(style, 1e-6)^0.6 * max(calibrated DINOv2 content, 1e-6)^0.4",
        },
        "archived_content_proxy": {
            "calibration": calibration,
            **reference_diagnostics(content),
            "tier_quantiles": {
                tier: dict(zip(("p10", "p50", "p90"), np.quantile(values, (0.1, 0.5, 0.9)).tolist()))
                for tier, values in zip(TIERS, content, strict=True)
            },
            "degraded_in_archived_content_band": int(np.sum((0.15 <= content[2]) & (content[2] <= 0.65))),
            "interpretation": (
                "Calibrated DINOv2 similarity is a content retention proxy. DINOv2 scores were also "
                "used to select degraded references. Independent human content labels are unavailable."
            ),
        },
    }
    if args.predictions is None:
        if args.frozen_v1:
            raise ValueError("--frozen-v1 requires --predictions")
        return report

    raw = args.predictions.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    metadata = run_metadata(args.predictions, digest, baseline=args.frozen_v1)
    matched, csv_run = prediction_matrix(args.predictions, raw, ids, baseline=args.frozen_v1)
    if (metadata is None or metadata["mode"] != "fr"
            or any(csv_run.get(key) != metadata[key] for key in ("mode", "variant"))):
        raise ValueError("Provide FR dev_predictions.csv with its adjacent dev_report.json")
    mismatched, _ = prediction_matrix(args.predictions, raw, ids, baseline=args.frozen_v1,
                                      mismatch_rows={row["id"]: row for row in rows})
    style = np.array([row["scores"] for row in rows])
    reference_ids = {
        row["image_id"]: row["mismatch_reference_id"]
        for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    }
    same_pairs = all(reference_ids[item_id] == pairs[item_id]["mismatched_ref_id"] for item_id in ids)
    report["run"] = {**metadata, "dev_predictions_sha256": digest}
    pure = metrics(matched, style)
    joint = metrics(matched, joint_labels(style, content[0]))
    report["matched_reference"] = {
        "macro": {"pure_style": pure["macro"], "joint": joint["macro"]},
        "per_style": {
            name: {"pure_style": pure["per_style"][name], "joint": joint["per_style"][name]}
            for name in STYLES
        },
    }
    report["reference_swap"] = {
        "overall": compare_references(matched, mismatched),
        "per_style": {name: compare_references(matched[:, index], mismatched[:, index])
                      for index, name in enumerate(STYLES)},
        "mismatched_against_same_pure_style": metrics(mismatched, style),
        "archive_mismatched_pair_ids_agree": same_pairs,
        "interpretation": (
            "Target images stay fixed and reference identities change to a cross-group permutation. "
                            "Paired win rates measure reference sensitivity. No FR predictions for degraded "
            "references or human content-retention labels are available."
        ),
    }
    if same_pairs:
        report["reference_swap"]["mismatched_against_joint"] = metrics(
            mismatched, joint_labels(style, content[1])
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--ratings", type=Path, required=True)
    parser.add_argument("--ratings-sha256")
    parser.add_argument("--predictions", type=Path,
                        help="FR dev_predictions.csv; omit for archival content diagnostics only")
    parser.add_argument("--frozen-v1", action="store_true", help="Read frozen-v1 predictions")
    parser.add_argument("--output", type=Path, required=True, help="New JSON report path")
    args = parser.parse_args()
    try:
        report = evaluate(args)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
