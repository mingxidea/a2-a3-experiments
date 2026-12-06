r"""Pair R03 or R01 pure-style development predictions with same-mode baselines.

Example, from the repository root:
  python results/A4/phase1-topiq-r03/compare_runs.py --mode fr \
    --candidate mid-bridge runs/fr-seed1 --candidate mid-bridge runs/fr-seed2 \
    --output results/A4/phase1-topiq-r03/paired_fr.json

Repeat a candidate family name for independently trained seeds with the same
configuration. By default the baselines are the frozen v1 and the R01 b4 and b8
runs. Pass --baseline NAME RUN for an explicit baseline or preceding ablation.
"""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
LEGACY = REPO / "style-topiq-r01-training"
sys.path.insert(0, str(LEGACY))
from topiq_data import RECONSTRUCTED_R01_SHA256, STYLES
from topiq_evaluate import METRICS, metric_deltas, metrics
from topiq_paired_intervals import read_predictions, resample, summarize


DEV_SHA = "7667c4139e1d4ba382f65bb36399b649a04866e82101de5be66e0a21554dea31"
RATINGS_FILE = "ratings_derived_reconstructed.csv"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def object_sha(obj):
    return sha(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                          allow_nan=False).encode())


def display_path(path):
    path = path.resolve()
    return str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)


def read_labels(manifest_path, ratings_path):
    manifest_raw = manifest_path.read_bytes()
    manifest = json.loads(manifest_raw)
    if set(manifest["splits"]) != {"train", "dev"} or tuple(manifest["styles"]) != STYLES:
        raise ValueError("Expected the ten-style train/dev manifest")
    dev = sorted(manifest["splits"]["dev"], key=lambda r: r["id"])
    ids = [r["id"] for r in dev]
    groups = [r["group"] for r in dev]
    compact = [(r["id"], r["group"], r["scores"]) for r in dev]
    if (len(dev) != 429 or len(set(ids)) != 429 or len(set(groups)) != 267 or
            any(r["training_split"] != "dev" for r in dev) or object_sha(compact) != DEV_SHA):
        raise ValueError("Development IDs, source groups or weighted labels differ from the frozen split")
    ratings_raw = ratings_path.read_bytes()
    if (sha(ratings_raw) != RECONSTRUCTED_R01_SHA256 or
            manifest["source_sha256"][RATINGS_FILE] != RECONSTRUCTED_R01_SHA256):
        raise ValueError("Unexpected R01 weighted ratings digest")
    expected = {r["id"]: r for r in dev}
    seen = set()
    reader = csv.DictReader(io.StringIO(ratings_raw.decode("utf-8-sig"), newline=""), strict=True)
    for row in reader:
        image_id = row["id"]
        if image_id not in expected:
            continue
        if image_id in seen:
            raise ValueError(f"Duplicate dev label ID {image_id}")
        seen.add(image_id)
        for j, style in enumerate(STYLES):
            # Identical to the R01 normalization, including quarter-point corrections.
            normalized = float((Decimal(row[style]) - 1) / 9)
            if normalized != expected[image_id]["scores"][j]:
                raise ValueError(f"Development truth mismatch for {image_id}, {style}")
    if seen != set(ids):
        raise ValueError("Missing development truth IDs in the weighted ratings table")
    return ids, groups, np.asarray([r["scores"] for r in dev]), sha(manifest_raw)


def metric_array(value):
    return np.asarray([[value["macro"][m], *(value["per_style"][s][m] for s in STYLES)]
                       for m in METRICS], dtype=float)


def metric_dict(array):
    def column(i):
        return {name: float(array[j, i]) if np.isfinite(array[j, i]) else None
                for j, name in enumerate(METRICS)}
    return {"macro": column(0), "per_style": {s: column(i + 1) for i, s in enumerate(STYLES)}}


def training_config(report, protocol, manifest_sha):
    if tuple(protocol["styles"]) != STYLES:
        raise ValueError("Training and comparison style orders differ")
    if "protocol" in report:
        if protocol["input_sha256"] != manifest_sha or protocol["seed"] != report["seed"]:
            raise ValueError("R03 manifest digest or seed differs between training and comparison")
        settings = {k: v for k, v in protocol.items() if k not in {
            "seed", "device_name", "threads", "init_checkpoint_sha256"}}
        init = protocol.get("init_checkpoint_sha256")
        # A multi-stage configuration can start from its own preceding-stage checkpoint per seed.
        settings["uses_previous_stage_checkpoint"] = init is not None
        version = "R03"
        seed = report["seed"]
    else:
        if protocol["ratings_sha256"] != RECONSTRUCTED_R01_SHA256:
            raise ValueError("Legacy run used a different weighted ratings table")
        s = protocol["settings"]
        settings = {k: v for k, v in s.items() if k not in {
            "seed", "repo", "ratings", "asset_root", "output", "device", "workers", "threads"}}
        settings.update({k: protocol.get(k) for k in ("base_checkpoint_sha256", "trainer_sha256", "pipeline_sha256")})
        init = protocol.get("frozen_v1_checkpoint_sha256") or protocol.get("base_checkpoint_sha256")
        version = "frozen-v1" if report["variant"] == "frozen-v1" else "R01"
        seed = None if version == "frozen-v1" else s["seed"]
    if (settings["mode"], settings["variant"]) != (report["mode"], report["variant"]):
        raise ValueError("Training settings and development report identify different runs")
    reported = {k: settings[k] for k in ("batch_size", "epochs", "patience", "head_lr", "backbone_lr",
                "loss", "rank_loss", "plcc_weight", "plcc_queue_size", "precision", "gate_init",
                "size", "crop", "no_flip", "reference_rank_weight") if k in settings}
    if version == "frozen-v1":
        reported = {"frozen_evaluation": True}
    return version, seed, init, object_sha([version, settings]), reported


@dataclass
class Run:
    predictions: np.ndarray
    absolute: dict
    info: dict


def load_run(path, mode, ids, labels, manifest_sha):
    path = Path(path)
    if path.is_dir():
        path = path / "dev_predictions.csv"
    if path.name != "dev_predictions.csv":
        raise ValueError(f"Expected a run directory or dev_predictions.csv: {path}")
    report_raw = path.with_name("dev_report.json").read_bytes()
    report = json.loads(report_raw)
    if report["mode"] != mode:
        raise ValueError(f"Expected {mode} predictions in {path}")
    values, meta, digest = read_predictions(path, ids, baseline=report["variant"] == "frozen-v1")
    if (meta["report_sha256"] != sha(report_raw) or
            (meta["mode"], meta["variant"]) != (mode, report["variant"])):
        raise ValueError(f"Run metadata changed while reading {path}")
    protocol = report["protocol"] if "protocol" in report else json.loads(path.with_name("protocol.json").read_bytes())
    version, seed, init, config_sha, settings = training_config(report, protocol, manifest_sha)
    absolute = metrics(values, labels)
    published = report["dev"]
    by_style = published["per_style"] if "per_style" in published else published["styles"]
    recorded = metric_array({"macro": published["macro"], "per_style": by_style})
    if not np.allclose(metric_array(absolute), recorded, rtol=0, atol=1e-6, equal_nan=True):
        raise ValueError(f"Recomputed absolute metrics differ from the published dev report: {path}")
    selection = report.get("selection") or {}
    return Run(values, absolute, {
        "mode": mode, "variant": report["variant"], "version": version, "training_seed": seed,
        "predictions": display_path(path), "predictions_sha256": digest, "report_sha256": sha(report_raw),
        "checkpoint_sha256": report.get("checkpoint_sha256") or protocol.get("frozen_v1_checkpoint_sha256"),
        "init_checkpoint_sha256": init, "training_config_sha256_excluding_seed": config_sha,
        "training_settings": settings,
        "selected_epoch": selection.get("epoch"), "selected_weights": selection.get("weights"),
    })


def default_baselines(mode):
    prefix = "nr-post-attention" if mode == "nr" else "fr-transfer-nr-post-attention"
    runs = REPO / "results-r01"
    return [(name, runs / folder) for name, folder in (
        ("frozen-v1", mode + "-v1"), ("R01-b4", prefix), ("R01-b8", prefix + "-b8-e24"))]


def evaluate(args):
    ids, groups, labels, manifest_sha = read_labels(args.manifest, args.ratings)
    runs = {}

    def add(path):
        path = Path(path).resolve()
        path = path / "dev_predictions.csv" if path.is_dir() else path
        if path not in runs:
            runs[path] = load_run(path, args.mode, ids, labels, manifest_sha)
        return path

    requested = args.baseline if args.baseline else default_baselines(args.mode)
    if len(requested) != len({name for name, _ in requested}):
        raise ValueError("Baseline names must be unique")
    missing = []
    bases = {}
    for name, path in requested:
        if not args.baseline and not (Path(path) / "dev_predictions.csv").is_file():
            missing.append(name)
            continue
        bases[name] = add(path)
    if not bases:
        raise ValueError("No frozen predictions available. Specify a same-mode --baseline NAME RUN")
    families = defaultdict(list)
    for name, path in args.candidate:
        families[name].append(add(path))
    for name, paths in families.items():
        info = [runs[p].info for p in paths]
        if (len({i["training_seed"] for i in info}) != len(info) or
                len({i["training_config_sha256_excluding_seed"] for i in info}) != 1 or
                len({i["predictions_sha256"] for i in info}) != len(info)):
            raise ValueError(f"{name} must contain distinct training seeds and predictions with the same configuration")

    # Against labels themselves, reference SRCC/PLCC are one when defined and RMSE is zero.
    # Subtracting two runs' draws cancels that common reference and uses identical source samples.
    paths = list(runs)
    samples, n_groups = resample(labels, labels, [runs[p].predictions for p in paths], groups,
                                  samples=args.bootstrap_samples, seed=args.seed)
    draws = dict(zip(paths, samples, strict=True))

    def compare(absolute, candidate_draws):
        return {name: summarize(candidate_draws - draws[p], metric_deltas(absolute, runs[p].absolute), .95)
                for name, p in bases.items()}

    results = {}
    for name, paths in families.items():
        paths = sorted(paths, key=lambda p: runs[p].info["training_seed"])
        points = np.stack([metric_array(runs[p].absolute) for p in paths])
        mean = metric_dict(points.mean(axis=0))
        sd = metric_dict(points.std(axis=0, ddof=1)) if len(paths) > 1 else None
        seed_results = [{**runs[p].info, "metrics": runs[p].absolute,
                         "paired_differences": compare(runs[p].absolute, draws[p])} for p in paths]
        results[name] = {
            "seeds": seed_results, "n_training_seeds": len(paths), "metrics_mean": mean,
            "metrics_sample_sd": sd,
            "paired_differences_of_seed_mean": compare(mean, np.mean([draws[p] for p in paths], axis=0)),
        }
    return {
        "mode": args.mode, "split": "dev", "target": "calibrated pure style, (rating - 1) / 9",
        "n_images": len(ids), "n_source_groups": n_groups, "styles": list(STYLES),
        "data": {"manifest_sha256": manifest_sha, "weighted_ratings_sha256": RECONSTRUCTED_R01_SHA256,
                 "dev_id_group_labels_sha256": DEV_SHA, "checked_label_cells": labels.size},
        "bootstrap": {"samples": args.bootstrap_samples, "seed": args.seed, "confidence": .95,
                      "method": "267 whole source groups with replacement, common draws, percentile intervals",
                      "direction": "candidate minus baseline; lower RMSE is better",
                      "seed_summary": "mean of seed metrics, not an ensemble; sample SD uses ddof=1, null for one seed; source intervals condition on the supplied seeds"},
        "baselines": {name: {**runs[p].info, "metrics": runs[p].absolute} for name, p in bases.items()},
        "missing_default_baselines": missing, "candidates": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", required=True, choices=("nr", "fr"))
    parser.add_argument("--manifest", type=Path, default=HERE / "train_dev.json")
    parser.add_argument("--ratings", type=Path, default=LEGACY / "data" / RATINGS_FILE)
    parser.add_argument("--candidate", nargs=2, action="append", required=True, metavar=("FAMILY", "RUN"))
    parser.add_argument("--baseline", nargs=2, action="append", metavar=("NAME", "RUN"))
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261120, help="source-resampling seed")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.bootstrap_samples < 2 or args.seed < 0:
        parser.error("Expected at least two bootstrap draws and a nonnegative resampling seed")
    if args.output.resolve() in {args.manifest.resolve(), args.ratings.resolve()} or args.output.name in {
            "dev_report.json", "protocol.json", "dev_predictions.csv", "best.pt", "dev_trace.json"}:
        parser.error("Choose a comparison output distinct from training inputs and artifacts")
    result = evaluate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, mode="w", encoding="utf-8", delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(result, stream, allow_nan=False, ensure_ascii=False, indent=2)
            stream.write("\n")
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(args.output)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
