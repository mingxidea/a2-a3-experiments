"""Report paired development metric intervals for multiple candidates against one frozen v1."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from topiq_data import STYLES, load_rows
from topiq_evaluate import METRICS, column_correlations, metric_deltas, metrics, prediction_matrix, run_metadata


def read_predictions(path, ids, *, baseline):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    values, metadata = prediction_matrix(path, raw, ids, baseline=baseline)
    report = run_metadata(path, digest, baseline=baseline)
    if report is not None:
        if any(report[key] != value for key, value in metadata.items()):
            raise ValueError(f"Run report and prediction CSV disagree for {path}")
        metadata.update(report)
    return values, metadata, digest


def resample(labels, baseline, candidates, group_ids, *, samples, seed):
    by_group = defaultdict(list)
    for index, group in enumerate(group_ids):
        by_group[group].append(index)
    groups = [by_group[key] for key in sorted(by_group)]
    if len(groups) < 2:
        raise ValueError("Paired source bootstrap requires at least two dev groups")
    rng = np.random.default_rng(seed)
    draws = np.empty((len(candidates), samples, len(METRICS), len(STYLES)))
    for draw in range(samples):
        chosen = rng.integers(len(groups), size=len(groups))
        indexes = np.concatenate([groups[index] for index in chosen])
        target = labels[indexes]
        ranked_target = rankdata(target, axis=0)

        def scores(values):
            values = values[indexes]
            return np.stack((
                column_correlations(rankdata(values, axis=0), ranked_target),
                column_correlations(values, target),
                np.sqrt(np.mean((values - target) ** 2, axis=0)),
            ))

        baseline_scores = scores(baseline)
        for index, candidate in enumerate(candidates):
            draws[index, draw] = scores(candidate) - baseline_scores
    return draws, len(groups)


def summarize(candidate_draws, point, confidence):
    tail = (1.0 - confidence) / 2.0

    def summarize_column(values, estimate):
        valid = values[np.isfinite(values)]
        interval = None
        if estimate is not None and len(valid) >= 2:
            interval = np.quantile(valid, [tail, 1.0 - tail]).tolist()
        return {
            "point_estimate": estimate,
            "interval": interval,
            "valid_samples": len(valid),
            "undefined_samples": len(values) - len(valid),
        }

    macro = candidate_draws.mean(axis=2)
    return {
        "macro": {
            name: summarize_column(macro[:, index], point["macro"][name])
            for index, name in enumerate(METRICS)
        },
        "per_style": {
            style: {
                name: summarize_column(candidate_draws[:, index, column], point["per_style"][style][name])
                for index, name in enumerate(METRICS)
            }
            for column, style in enumerate(STYLES)
        },
    }


def evaluate(args):
    splits, audit = load_rows(args.repo, args.ratings, expected_sha256=args.ratings_sha256)
    rows = sorted(splits["dev"], key=lambda row: row["id"])
    ids = [row["id"] for row in rows]
    group_ids = [row["group"] for row in rows]
    labels = np.array([row["scores"] for row in rows])
    baseline, baseline_metadata, baseline_digest = read_predictions(args.baseline, ids, baseline=True)
    candidates = [read_predictions(path, ids, baseline=False) for path in args.candidate]
    modes = {metadata["mode"] for metadata in [baseline_metadata, *(item[1] for item in candidates)]
             if "mode" in metadata}
    if len(modes) > 1:
        raise ValueError("Baseline and candidate runs must use the same mode")
    draws, n_groups = resample(labels, baseline, [item[0] for item in candidates], group_ids,
                              samples=args.bootstrap_samples, seed=args.seed)
    baseline_metrics = metrics(baseline, labels)
    results = []
    for path, (values, metadata, digest), candidate_draws in zip(args.candidate, candidates, draws, strict=True):
        point = metric_deltas(metrics(values, labels), baseline_metrics)
        results.append({
            "predictions": str(path),
            "predictions_sha256": digest,
            "run_metadata": metadata,
            **summarize(candidate_draws, point, args.confidence),
        })
    return {
        "split": "dev",
        "n_images": len(ids),
        "dataset_sha256": audit["input_sha256"],
        "frozen_v1": {
            "predictions": str(args.baseline),
            "predictions_sha256": baseline_digest,
            "run_metadata": baseline_metadata,
        },
        "bootstrap": {
            "difference": "candidate_minus_frozen_v1",
            "unit": "frozen_source_group",
            "method": "paired_percentile",
            "confidence": args.confidence,
            "samples": args.bootstrap_samples,
            "n_source_groups": n_groups,
            "seed": args.seed,
        },
        "candidates": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--ratings", type=Path, required=True)
    parser.add_argument("--ratings-sha256")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, action="append", required=True, help="Repeat for each candidate")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20261120)
    args = parser.parse_args()
    if args.bootstrap_samples < 2 or args.seed < 0 or not 0.0 < args.confidence < 1.0:
        parser.error("Expected at least two bootstrap samples, a nonnegative seed and confidence in (0, 1)")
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
