"""Score archived development reference tiers with frozen NR style and DINOv2 content."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from topiq_data import SHA256, STYLES, load_rows, read_table
from topiq_evaluate import metrics, prediction_matrix, run_metadata


ARCHIVE = Path("results/A3/joint-topiq-fr")
TIERS = ("matched", "mismatched", "degraded")
# Archive receipt at 8996816, since later versions may include sealed test outputs.
ARCHIVE_HASHES = {
    "dev_pairs.csv": "cab3686bf13830ea58a5356ff5d1a8471b1b1e0febd2d7d37faf44723ccc213e",
    "content_calibration.json": "6c2213e774f15460fcc18c0a413a71b7d369832dcbc1aba315869bb747cc15bc",
}


def read_archive(repo, rows, train_count):
    directory = repo / ARCHIVE
    for name, expected in ARCHIVE_HASHES.items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{name} differs from the frozen archive at 8996816")
    calibration = json.loads((directory / "content_calibration.json").read_bytes())
    low, high = calibration["tau_low"], calibration["tau_high"]
    shift = calibration["negative_shift"]
    if (calibration["calibration_split"] != "train_only" or calibration["n"] != train_count
            or not -1 <= low < high <= 1 or not 0 < shift < len(rows)):
        raise ValueError("Invalid archived train-only DINOv2 calibration")

    _, pairs, pairs_digest = read_table(directory / "dev_pairs.csv")
    if pairs_digest != ARCHIVE_HASHES["dev_pairs.csv"]:
        raise ValueError("The dev pair archive changed while loading")
    if pairs.keys() != {row["id"] for row in rows}:
        raise ValueError("Archived dev pairs must cover exactly the frozen development IDs")

    # The archived train_joint.load_inputs uses the circular shift over group/ID order.
    ordered = sorted(rows, key=lambda row: (row["group"], row["id"]))
    for row, wrong in zip(ordered, ordered[shift:] + ordered[:shift], strict=True):
        pair = pairs[row["id"]]
        expected = {
            "group": row["group"],
            "target_sha256": row["target_sha256"],
            "matched_ref_sha256": row["reference_sha256"],
            "mismatched_ref_id": wrong["id"],
            "mismatched_ref_group": wrong["group"],
            "mismatched_ref_sha256": wrong["reference_sha256"],
        }
        degraded_hash = pair["degraded_ref_png_sha256"]
        if (any(pair[key] != value for key, value in expected.items())
                or wrong["group"] == row["group"]
                or wrong["reference_sha256"] in {row["reference_sha256"], row["target_sha256"]}
                or not SHA256.fullmatch(degraded_hash)
                or not 0 <= int(pair["variant"]) < calibration["degraded_max_seeded_attempts"]):
            raise ValueError(f"Inconsistent archived reference tiers for {row['id']}")

    content = np.array([[float(pairs[row["id"]][f"{tier}_c"]) for row in rows] for tier in TIERS])
    if not np.all(np.isfinite(content) & (content >= 0) & (content <= 1)):
        raise ValueError("Archived DINOv2 content values must be finite and in [0, 1]")
    return pairs, content, {
        "source": "Frozen archived DINOv2 scores, calibrated on train only",
        "tau_low": low, "tau_high": high, "negative_shift": shift,
        "checkpoint_files_sha256": calibration["dinov2_sha256"],
    }


def read_frozen_nr(path, ids):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    metadata = run_metadata(path, digest, baseline=True)
    values, csv_metadata = prediction_matrix(path, raw, ids, baseline=True)
    if metadata is None or any(csv_metadata.get(key) != metadata[key] for key in ("mode", "variant")):
        raise ValueError("Provide a frozen-v1 NR dev_predictions.csv with its runner dev_report.json")
    if metadata["mode"] != "nr":
        raise ValueError("Expected NR style predictions")
    return values, {"dev_predictions_sha256": digest, **metadata}


def reference_diagnostics(values):
    matched, mismatched, degraded = values
    comparisons = (
        ("matched_vs_mismatched", matched, mismatched),
        ("matched_vs_degraded", matched, degraded),
        ("degraded_vs_mismatched", degraded, mismatched),
    )
    return {
        "tier_mean": {tier: float(value.mean()) for tier, value in zip(TIERS, values, strict=True)},
        "paired": {
            name: {
                "mean_difference": float((left - right).mean()),
                "win_rate": float((left > right).mean()),
                "tie_rate": float((left == right).mean()),
            }
            for name, left, right in comparisons
        },
    }


def write_scores(path, ids, pairs, style, content, joint):
    fields = ["id", "tier", "target_sha256", "reference_sha256", "content",
              *(f"style_{name}" for name in STYLES)]
    if joint is not None:
        fields += [f"joint_{name}" for name in STYLES]
    ref_fields = ("matched_ref_sha256", "mismatched_ref_sha256", "degraded_ref_png_sha256")
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for i, item_id in enumerate(ids):
            pair = pairs[item_id]
            for j, (tier, ref_field) in enumerate(zip(TIERS, ref_fields, strict=True)):
                row = [item_id, tier, pair["target_sha256"], pair[ref_field], content[j, i], *style[i]]
                if joint is not None:
                    row += joint[j, i].tolist()
                writer.writerow(row)


def evaluate(args):
    """Reuse archived joint_data tier scores and formulas without opening model or image files."""
    splits, audit = load_rows(args.repo, args.ratings, expected_sha256=args.ratings_sha256)
    rows = sorted(splits["dev"], key=lambda row: row["id"])
    ids = [row["id"] for row in rows]
    pairs, content, calibration = read_archive(args.repo, rows, len(splits["train"]))
    style, nr_metadata = read_frozen_nr(args.nr_predictions, ids)
    # Archive joint_data.label_joint formula, with predictions substituted for style labels.
    joint = None
    if args.include_joint:
        joint = np.maximum(style[None], 1e-6)**0.6 * np.maximum(content[:, :, None], 1e-6)**0.4
    labels = np.array([row["scores"] for row in rows])
    report = {
        "split": "dev",
        "baseline": "frozen_v1_nr_style_plus_archived_dinov2_content",
        "n_dev_targets": len(rows),
        "n_reference_pairs": len(TIERS) * len(rows),
        "training_performed": False,
        "input_sha256": {"dataset": audit["input_sha256"], "archive": ARCHIVE_HASHES},
        "nr_run": nr_metadata,
        "calibration": calibration,
        "style_against_weighted_preferences": metrics(style, labels),
        "style_tiers": {
            "reference_invariant_by_construction": True,
            "applies_to": list(TIERS),
        },
        "content_pair_diagnostics": reference_diagnostics(content),
        "degraded_in_archived_content_band": int(np.count_nonzero((0.15 <= content[2]) & (content[2] <= 0.65))),
        "interpretation": (
            "Style metrics compare frozen NR predictions with weighted style preferences. "
            "Content diagnostics compare the archived DINOv2 scores across reference tiers. "
            "The degradation tiers were selected using these same content scores, so their "
            "ordering is a protocol diagnostic. Independent human content labels are absent."
        ),
    }
    if joint is not None:
        report["fixed_joint_pair_diagnostics"] = {
            "style_weight": 0.6, "content_weight": 0.4,
            **reference_diagnostics(joint),
        }
    if args.scores_csv:
        write_scores(args.scores_csv, ids, pairs, style, content, joint)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--ratings", type=Path, required=True, help="Weighted ratings CSV")
    parser.add_argument("--ratings-sha256")
    parser.add_argument("--nr-predictions", type=Path, required=True,
                        help="Runner frozen-v1 NR dev_predictions.csv with adjacent dev_report.json")
    parser.add_argument("--output", type=Path, required=True, help="New JSON report path")
    parser.add_argument("--scores-csv", type=Path, help="Optional new CSV of the three reference tiers")
    parser.add_argument("--include-joint", action="store_true", help="Include the fixed .6/.4 geometric score")
    args = parser.parse_args()
    outputs = [args.output, *([args.scores_csv] if args.scores_csv else [])]
    if len({path.resolve() for path in outputs}) != len(outputs) or any(path.exists() for path in outputs):
        parser.error("Choose distinct destinations for new report and score files")
    try:
        for path in outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
        report = evaluate(args)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
