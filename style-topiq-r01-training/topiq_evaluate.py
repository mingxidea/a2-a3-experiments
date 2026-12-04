"""Compare development-only Style-TOPIQ predictions against the same weighted scores."""

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from topiq_data import STYLES, load_rows


METRICS = ("srcc", "plcc", "rmse")


def prediction_matrix(path, raw, expected_ids, *, baseline, mismatch_rows=None):
    prefix = "reference_mismatch_" if mismatch_rows is not None else "prediction_"
    columns = [prefix + style for style in STYLES]
    required = {"image_id", *columns}
    if mismatch_rows is not None:
        required.add("mismatch_reference_id")
    by_id = {}
    mismatch_references = set()
    metadata = {}
    expected = set(expected_ids)
    with io.StringIO(raw.decode("utf-8-sig"), newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        if "" in header or len(header) != len(set(header)) or not required.issubset(header):
            raise ValueError(f"Invalid prediction header in {path}; required columns: {', '.join(sorted(required))}")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Wrong number of fields in {path} on line {reader.line_num}")
            image_id = row["image_id"]
            if image_id not in expected:
                raise ValueError(f"Unexpected image ID in {path} on line {reader.line_num}; only dev IDs allowed")
            if image_id in by_id:
                raise ValueError(f"Duplicate image ID in {path} on line {reader.line_num}: {image_id}")
            if "split" in row and row["split"] != "dev":
                raise ValueError(f"Non-dev split in {path} on line {reader.line_num}")
            if "training_split" in row and row["training_split"] != "dev":
                raise ValueError(f"Non-dev training_split in {path} on line {reader.line_num}")
            for key in ("mode", "variant"):
                if key in row and (not row[key] or metadata.setdefault(key, row[key]) != row[key]):
                    raise ValueError(f"Empty or inconsistent {key} in {path} on line {reader.line_num}")
            if mismatch_rows is not None:
                reference_id = row["mismatch_reference_id"]
                if reference_id not in expected or reference_id in mismatch_references:
                    raise ValueError(f"Invalid dev reference permutation in {path} on line {reader.line_num}")
                target, reference = mismatch_rows[image_id], mismatch_rows[reference_id]
                if (target["group"] == reference["group"]
                        or reference["reference_sha256"] in (target["reference_sha256"], target["target_sha256"])):
                    raise ValueError(f"Invalid mismatched reference in {path} on line {reader.line_num}")
                mismatch_references.add(reference_id)
            try:
                values = np.array([float(row[column]) for column in columns])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid prediction value in {path} on line {reader.line_num}") from exc
            if not np.all(np.isfinite(values) & (values >= 0.0) & (values <= 1.0)):
                raise ValueError(f"Predictions must be finite and in [0, 1] in {path} on line {reader.line_num}")
            by_id[image_id] = values
    missing = expected - by_id.keys()
    if missing:
        raise ValueError(f"{path} is missing {len(missing)} dev IDs, including {min(missing)}")
    if "mode" in metadata and metadata["mode"] not in ("nr", "fr"):
        raise ValueError(f"Invalid mode in {path}")
    if "variant" in metadata and baseline != (metadata["variant"] == "frozen-v1"):
        raise ValueError(f"Unexpected {'baseline' if baseline else 'candidate'} variant in {path}")
    return np.stack([by_id[image_id] for image_id in expected_ids]), metadata


def run_metadata(predictions, digest, *, baseline):
    report_path = predictions.with_name("dev_report.json")
    if predictions.name != "dev_predictions.csv" or not report_path.is_file():
        return None
    raw = report_path.read_bytes()
    report = json.loads(raw)
    if not isinstance(report, dict) or report.get("dev_predictions_sha256") != digest:
        raise ValueError(f"Prediction digest mismatch in {report_path}")
    mode, variant = report.get("mode"), report.get("variant")
    if mode not in ("nr", "fr") or not isinstance(variant, str) or not variant:
        raise ValueError(f"Invalid mode or variant in {report_path}")
    if baseline != (variant == "frozen-v1"):
        raise ValueError(f"Unexpected variant for {'baseline' if baseline else 'candidate'} in {report_path}")
    return {"mode": mode, "variant": variant, "report_sha256": hashlib.sha256(raw).hexdigest()}


def column_correlations(left, right):
    left = left - left[0]
    left = left - left.mean(axis=0)
    right = right - right[0]
    right = right - right.mean(axis=0)
    norm = np.linalg.norm(left, axis=0) * np.linalg.norm(right, axis=0)
    return np.clip(
        np.divide((left * right).sum(axis=0), norm, out=np.full(left.shape[1], np.nan), where=norm > 0),
        -1.0,
        1.0,
    )


def finite(value):
    return float(value) if np.isfinite(value) else None


def metrics(predictions, labels):
    srcc = column_correlations(rankdata(predictions, axis=0), rankdata(labels, axis=0))
    plcc = column_correlations(predictions, labels)
    rmse = np.sqrt(np.mean((predictions - labels) ** 2, axis=0))
    values = dict(zip(METRICS, (srcc, plcc, rmse), strict=True))
    return {
        "macro": {name: finite(scores.mean()) for name, scores in values.items()},
        "per_style": {
            style: {name: finite(scores[index]) for name, scores in values.items()}
            for index, style in enumerate(STYLES)
        },
    }


def metric_deltas(candidate, baseline):
    def subtract(left, right):
        return {name: left[name] - right[name] if left[name] is not None and right[name] is not None else None
                for name in METRICS}

    return {
        "macro": subtract(candidate["macro"], baseline["macro"]),
        "per_style": {
            style: subtract(candidate["per_style"][style], baseline["per_style"][style])
            for style in STYLES
        },
    }


def paired_bootstrap(candidate, baseline, labels, group_ids, *, samples, confidence, seed, point):
    by_group = defaultdict(list)
    for index, group_id in enumerate(group_ids):
        by_group[group_id].append(index)
    groups = [by_group[key] for key in sorted(by_group)]
    if len(groups) < 2:
        raise ValueError("Paired source bootstrap requires at least two dev groups")

    rng = np.random.default_rng(seed)
    delta = np.empty(samples)
    for draw in range(samples):
        chosen = rng.integers(len(groups), size=len(groups))
        indexes = np.concatenate([groups[index] for index in chosen])
        ranked_labels = rankdata(labels[indexes], axis=0)
        candidate_srcc = column_correlations(rankdata(candidate[indexes], axis=0), ranked_labels)
        baseline_srcc = column_correlations(rankdata(baseline[indexes], axis=0), ranked_labels)
        delta[draw] = (candidate_srcc - baseline_srcc).mean()

    valid = delta[np.isfinite(delta)]
    # A discarded draw has at least one constant style vector. Keep its count visible.
    interval = None
    if point is not None and len(valid) >= 2:
        tail = (1.0 - confidence) / 2.0
        interval = np.quantile(valid, [tail, 1.0 - tail]).tolist()
    return {
        "metric": "macro_srcc",
        "difference": "candidate_minus_frozen_v1",
        "unit": "frozen_source_group",
        "method": "paired_percentile",
        "point_estimate": point,
        "confidence": confidence,
        "interval": interval,
        "samples": samples,
        "valid_samples": len(valid),
        "undefined_samples": samples - len(valid),
        "n_source_groups": len(groups),
        "seed": seed,
    }


def evaluate(args):
    splits, audit = load_rows(args.repo, args.ratings, expected_sha256=args.ratings_sha256)
    rows = sorted(splits["dev"], key=lambda row: row["id"])
    ids = [row["id"] for row in rows]
    groups = [row["group"] for row in rows]
    if len(ids) < 2 or len(ids) != len(set(ids)) or not all(groups):
        raise ValueError("Invalid development IDs or source groups")
    labels = np.array([row["scores"] for row in rows])
    if labels.shape != (len(ids), len(STYLES)) or not np.all(
        np.isfinite(labels) & (labels >= 0.0) & (labels <= 1.0)
    ):
        raise ValueError("Development label vectors must be complete, finite and in [0, 1]")

    baseline_raw, candidate_raw = args.baseline.read_bytes(), args.candidate.read_bytes()
    baseline_digest = hashlib.sha256(baseline_raw).hexdigest()
    candidate_digest = hashlib.sha256(candidate_raw).hexdigest()
    baseline, baseline_run = prediction_matrix(args.baseline, baseline_raw, ids, baseline=True)
    candidate, candidate_run = prediction_matrix(args.candidate, candidate_raw, ids, baseline=False)
    for run, path, digest, is_baseline in (
        (baseline_run, args.baseline, baseline_digest, True),
        (candidate_run, args.candidate, candidate_digest, False),
    ):
        source = run_metadata(path, digest, baseline=is_baseline)
        if source is not None:
            if any(source[key] != value for key, value in run.items()):
                raise ValueError(f"Run report and prediction CSV disagree for {path}")
            run.update(source)
    if "mode" in baseline_run and "mode" in candidate_run and baseline_run["mode"] != candidate_run["mode"]:
        raise ValueError("Baseline and candidate runs must use the same mode")
    baseline_metrics, candidate_metrics = metrics(baseline, labels), metrics(candidate, labels)
    delta = metric_deltas(candidate_metrics, baseline_metrics)
    report = {
        "split": "dev",
        "n_images": len(ids),
        "styles": list(STYLES),
        "prediction_scale": [0, 1],
        "input_sha256": {
            "dataset": audit["input_sha256"],
            "frozen_v1_predictions": baseline_digest,
            "candidate_predictions": candidate_digest,
        },
        "run_metadata": {"frozen_v1": baseline_run, "candidate": candidate_run},
        "frozen_v1": baseline_metrics,
        "candidate": candidate_metrics,
        "delta_candidate_minus_frozen_v1": delta,
        "paired_source_bootstrap": paired_bootstrap(
            candidate, baseline, labels, groups, samples=args.bootstrap_samples, confidence=args.confidence,
            seed=args.seed, point=delta["macro"]["srcc"],
        ),
    }
    if args.reference_mismatch:
        if candidate_run.get("mode", "fr") != "fr":
            raise ValueError("Reference mismatch evaluation requires an FR candidate")
        mismatch, _ = prediction_matrix(
            args.candidate, candidate_raw, ids, baseline=False, mismatch_rows={row["id"]: row for row in rows},
        )
        mismatch_metrics = metrics(mismatch, labels)
        report["candidate_reference_mismatch"] = mismatch_metrics
        report["delta_mismatch_minus_candidate"] = metric_deltas(mismatch_metrics, candidate_metrics)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Official Style-TOPIQ repository root")
    parser.add_argument("--ratings", type=Path, required=True, help="Weighted ratings table for train/dev")
    parser.add_argument("--ratings-sha256", help="Expected digest of the weighted ratings table")
    parser.add_argument("--baseline", type=Path, required=True, help="Frozen v1 dev_predictions.csv for the same mode")
    parser.add_argument("--candidate", type=Path, required=True, help="Candidate dev_predictions.csv")
    parser.add_argument("--output", type=Path, required=True, help="JSON report destination")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--reference-mismatch", action="store_true", help="Also score reference_mismatch_<Style> columns")
    args = parser.parse_args()
    if args.bootstrap_samples < 2 or args.seed < 0 or not 0.0 < args.confidence < 1.0:
        parser.error("Expected at least two bootstrap samples, a nonnegative seed and confidence in (0, 1)")
    if args.output.resolve() in {path.resolve() for path in (args.ratings, args.baseline, args.candidate)}:
        parser.error("Choose a report destination distinct from all inputs")
    try:
        report = evaluate(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
