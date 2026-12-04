#!/usr/bin/env python3
"""Compare FR and content-head ordering against pinned DINOv2 on real Kodak rates."""

import argparse
import csv
import hashlib
import io
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from fr_kodak import GRID, RATES, SOURCES, STYLES, parse_id, read_manifest


COMMIT = "8996816a23c95a3c0af8db90f122f9b0b1f2364d"
DEFAULT_ARCHIVE = Path(__file__).with_name("archive") / "kodak24"
ARCHIVE_SHA256 = {
    "dinov2.json": "f00c72e01d6f4ed0a3a8f6769b708e11c53ccabc7528bbef26f8ad066a01a688",
    "dinov2.receipt.json": "5d1037f39ce4b09895cb17efa64bc289621747989377b73f05bbeecd47684911",
    "inventory.json": "26b99165b857304656bd23acadfa972c92dce2f4bac59248355172703bfca702",
    "official-scorer.sha256": "b59597515cb29edc114434fcf1d4860150dbde7ef7de243dbdb6f5072addd8ec",
}
SCORE_NAMES = ("original_fr", "selected_fr", "content_head")
RATE_PAIRS = tuple(combinations(range(len(RATES)), 2))


def stamp(value):
    # Exact serialization used by the pinned official scorer.
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def archive_scores(archive):
    inputs = {}
    for name, digest in ARCHIVE_SHA256.items():
        raw = (archive / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Archive file differs from its pinned digest: {name}")
        inputs[name] = raw
    receipt = json.loads(inputs["dinov2.receipt.json"])
    protocol = stamp([inputs["official-scorer.sha256"].decode().strip(),
                      "dinov2", sorted(receipt["weights_sha256"].values())])
    if (receipt["protocol"] != protocol or receipt["metric"] != "dinov2"
            or receipt["inventory_sha256"] != ARCHIVE_SHA256["inventory.json"]
            or receipt["scored"] != receipt["applicable"] or receipt["scored"] != len(GRID)
            or receipt["missing"] != 0):
        raise ValueError("DINOv2 receipt does not describe the pinned complete Kodak24 inventory")
    inventory = {}
    scores = {}
    cache = json.loads(inputs["dinov2.json"])
    for row in json.loads(inputs["inventory.json"]):
        key = row["source"], row["tag"], row["style"]
        if key in inventory:
            raise ValueError(f"Duplicate Kodak item in archived inventory: {key}")
        image_digest, reference_digest = row["image_sha256"], row["reference_sha256"]
        value = float(cache[stamp([protocol, image_digest, reference_digest])]["dinov2"])
        if not np.isfinite(value) or not -1 <= value <= 1:
            raise ValueError(f"Invalid archived cosine similarity for {key}")
        inventory[key] = image_digest, reference_digest
        scores[key] = value
    if inventory.keys() != set(GRID):
        raise ValueError("Expected complete Kodak24 inventory")
    return inventory, scores, protocol


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_assets(inventory, manifest, asset_root):
    targets, references = read_manifest(manifest, asset_root.resolve(strict=True))
    ref_digests = {source: file_sha256(path) for source, path in references.items()}
    for key, path in targets.items():
        if (file_sha256(path), ref_digests[key[0]]) != inventory[key]:
            raise ValueError(f"Target or reference PNG differs from frozen inventory for {key}")
    return file_sha256(manifest)


def read_predictions(path, inventory):
    raw = path.read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    fields = reader.fieldnames or []
    required = {"id", "tier", "reference_sha256", "content_prediction",
                *(f"{mode}_{style}" for mode in ("original", "selected") for style in STYLES)}
    if len(fields) != len(set(fields)) or not required.issubset(fields):
        raise ValueError("Expected fr_kodak.py score output")
    matched = {}
    for row in reader:
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"Malformed prediction row #{reader.line_num}")
        if row["tier"] != "matched":
            continue
        key = parse_id(row["id"])
        image_digest, reference_digest = inventory[key]
        if (key in matched or row["reference_sha256"] != reference_digest
                or ("image_sha256" in row and row["image_sha256"] != image_digest)):
            raise ValueError(f"Duplicate or mismatched target/reference in prediction CSV: {key}")
        style = key[2]
        values = [float(row[name]) for name in (f"original_{style}", f"selected_{style}", "content_prediction")]
        if not all(np.isfinite(value) and 0 <= value <= 1 for value in values):
            raise ValueError(f"Invalid predictions for {key}")
        matched[key] = values
    if matched.keys() != set(GRID):
        raise ValueError("Incomplete matched FR predictions")
    return matched, hashlib.sha256(raw).hexdigest()


def summarise(dino, predictions, draws):
    # Axis order is source, rate pair, style and, for predictions, score kind.
    dino_order = np.sign(dino)
    predicted_order = np.sign(predictions)
    eligible = dino_order != 0
    total = int(eligible.sum())
    available_by_source = eligible.reshape(len(SOURCES), -1).sum(axis=1)
    same = (predicted_order == dino_order[..., None]) & eligible[..., None]
    predictions_tied = (predicted_order == 0) & eligible[..., None]
    agreement_counts = same.reshape(len(SOURCES), -1, len(SCORE_NAMES)).sum(axis=1)
    sample_total = available_by_source[draws].sum(axis=1)

    def difference_ci(left, right):
        counts = agreement_counts[:, left] - agreement_counts[:, right]
        sample = counts[draws].sum(axis=1)
        valid = sample_total > 0
        return {
            "point": float(counts.sum() / total) if total else None,
            "interval_95": np.quantile(sample[valid] / sample_total[valid], [0.025, 0.975]).tolist()
                           if valid.sum() >= 2 else None,
            "valid_draws": int(valid.sum()),
        }

    return {
        "comparisons": int(dino.size),
        "dino_ties": int(dino.size - total),
        "dino_non_tied_pairs": total,
        "systems": {
            name: {
                "agreement_count": int(agreement_counts[:, index].sum()),
                "prediction_ties_on_non_tied_dino_pairs": int(predictions_tied[..., index].sum()),
                "strict_agreement_rate": float(agreement_counts[:, index].sum() / total) if total else None,
            }
            for index, name in enumerate(SCORE_NAMES)
        },
        "deltas": {
            "selected_minus_original": difference_ci(1, 0),
            "content_head_minus_original": difference_ci(2, 0),
        },
    }


def evaluate(args):
    inventory, archived, protocol = archive_scores(args.archive)
    manifest_digest = verify_assets(inventory, args.manifest, args.asset_root)
    predictions, prediction_digest = read_predictions(args.predictions, inventory)
    shape = len(SOURCES), len(RATES), len(STYLES)
    dino = np.array([archived[key] for key in GRID]).reshape(shape)
    outputs = np.array([predictions[key] for key in GRID]).reshape(*shape, len(SCORE_NAMES))
    earlier, later = map(list, zip(*RATE_PAIRS, strict=True))
    dino = dino[:, later] - dino[:, earlier]
    outputs = outputs[:, later] - outputs[:, earlier]
    draws = np.random.default_rng(args.seed).integers(len(SOURCES), size=(args.samples, len(SOURCES)))
    tags = tuple(RATES)
    return {
        "archive_commit": COMMIT,
        "archive_sha256": ARCHIVE_SHA256,
        "dino_protocol": protocol,
        "manifest_sha256": manifest_digest,
        "predictions_sha256": prediction_digest,
        "verified_targets": len(inventory),
        "source_groups": len(SOURCES),
        "source_style_groups": len(SOURCES) * len(STYLES),
        "pairings_per_source_style_group": len(RATE_PAIRS),
        "bootstrap": {"unit": "Kodak source", "method": "paired percentile",
                      "confidence": 0.95, "samples": args.samples, "seed": args.seed},
        "overall": summarise(dino, outputs, draws),
        "by_style": {style: summarise(dino[:, :, index], outputs[:, :, index, :], draws)
                     for index, style in enumerate(STYLES)},
        "by_rate_pair": {f"{tags[left]}_vs_{tags[right]}": summarise(dino[:, index], outputs[:, index], draws)
                         for index, (left, right) in enumerate(RATE_PAIRS)},
        "interpretation": (
            "Within a source and target style, strict ordering agreement uses the sign of each "
            "two-rate score difference. DINOv2 ties are excluded and score ties on remaining pairs "
            "count as non-agreement. DINOv2 similarity is a post-selection content proxy."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("predictions", "manifest", "asset-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()
    if args.samples < 2 or args.seed < 0:
        parser.error("Require at least two draws and a nonnegative seed")
    try:
        if args.output.exists() or args.output.is_symlink():
            raise ValueError("Output must be a new file")
        result = evaluate(args)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
