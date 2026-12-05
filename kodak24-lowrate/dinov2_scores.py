#!/usr/bin/env python3
"""Run the pinned Kodak24 DINOv2 scorer and compare new and archived batches."""

import argparse
import csv
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
from random import Random
from statistics import quantiles
import subprocess
import sys

from score_results import (NEW_RATES, OLD_RATES, SOURCES, STYLES, WORKSPACE,
                           load_inventory, row_id, verify_asset)

COMMIT = "8996816a23c95a3c0af8db90f122f9b0b1f2364d"
OFFICIAL = "results/A3/rd-k32768/score.py"
SCORER_SHA256 = "0fefbaaeae26e6d99419f084402c7481ab3212d7c3e877c0b50c910786bc7fa9"
WEIGHTS = {
    "model.safetensors": "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841",
    "config.json": "f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70",
    "preprocessor_config.json": "14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828",
}
ARCHIVE = {
    "inventory.json": "26b99165b857304656bd23acadfa972c92dce2f4bac59248355172703bfca702",
    "dinov2.json": "f00c72e01d6f4ed0a3a8f6769b708e11c53ccabc7528bbef26f8ad066a01a688",
    "dinov2.receipt.json": "5d1037f39ce4b09895cb17efa64bc289621747989377b73f05bbeecd47684911",
    "official-scorer.sha256": "b59597515cb29edc114434fcf1d4860150dbde7ef7de243dbdb6f5072addd8ec",
}
CONTROLS = (("kodim01", "R020", "Vector"), ("kodim06", "R055", "Line"),
            ("kodim13", "R120", "Oil_Painting"), ("kodim24", "R160", "Ghibli"))


def stamp(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


PROTOCOL = stamp([SCORER_SHA256, "dinov2", sorted(WEIGHTS.values())])


def score_value(value):
    result = float(value["dinov2"])
    if not -1 <= result <= 1:
        raise ValueError("Invalid cosine similarity")
    return result


def archived_scores(path):
    for name, digest in ARCHIVE.items():
        verify_asset(path, name, digest)
    receipt = json.loads((path / "dinov2.receipt.json").read_bytes())
    inventory = load_inventory(path / "inventory.json", OLD_RATES)
    if (receipt["protocol"] != PROTOCOL or receipt["inventory_sha256"] != ARCHIVE["inventory.json"]
            or receipt["scored"] != receipt["applicable"] or receipt["scored"] != len(inventory)
            or receipt["missing"] or sorted(receipt["weights_sha256"].values()) != sorted(WEIGHTS.values())):
        raise ValueError("Invalid DINOv2 archive receipt")
    cache = json.loads((path / "dinov2.json").read_bytes())
    return inventory, {key: score_value(cache[stamp([PROTOCOL, row["image_sha256"],
                                                    row["reference_sha256"]])])
                       for key, row in inventory.items()}


def scoring_row(asset, root):
    row = {"style": asset["style"]}
    for field in ("image", "reference"):
        name = asset[field]
        digest = asset[f"{field}_sha256"]
        verify_asset(root, name, digest)
        row[field] = str((root / name).resolve())
        row[f"{field}_sha256"] = digest
    return row


def control_assets(old, old_input):
    controls = [old[key].copy() for key in CONTROLS]
    if old_input is not None:
        with old_input.open(encoding="utf-8-sig", newline="") as stream:
            paths = {}
            for row in csv.DictReader(stream, strict=True):
                if row["id"] in paths:
                    raise ValueError(f"Duplicate old asset ID: {row['id']}")
                paths[row["id"]] = row
        for key, control in zip(CONTROLS, controls):
            control.update({field: paths[row_id(key)][field] for field in ("image", "reference")})
    return controls


def run_official(repo, output, rows):
    verify_asset(repo, OFFICIAL, SCORER_SHA256)
    model = repo / "work/models/sc/dinov2-base"
    for name, digest in WEIGHTS.items():
        # A verified model installation can use symlinks to an existing cache.
        path = (model / name).resolve(strict=True)
        verify_asset(path.parent, path.name, digest)
    output.mkdir(parents=True, exist_ok=True)

    input_path = output / "dinov2-input.json"
    data = json.dumps(rows, indent=2).encode()
    if input_path.exists():
        if input_path.read_bytes() != data:
            raise ValueError("This DINOv2 workspace already contains a different inventory")
    else:
        with input_path.open("xb") as stream:
            stream.write(data)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    subprocess.run([sys.executable, str(repo / OFFICIAL), "--worker", "dinov2",
                    "--input", str(input_path), "--workspace", str(output)], env=env, check=True)
    result_dir = output / "scores"
    receipt = json.loads((result_dir / "dinov2.receipt.json").read_bytes())
    if (receipt["protocol"] != PROTOCOL or receipt["inventory_sha256"] != hashlib.sha256(data).hexdigest()
            or receipt["scored"] != len(rows) or receipt["missing"]
            or sorted(receipt["weights_sha256"].values()) != sorted(WEIGHTS.values())):
        raise ValueError("DINOv2 scoring receipt does not match the request")
    values = json.loads((result_dir / "dinov2.current.json").read_bytes())
    if len(values) != len(rows):
        raise ValueError("Incomplete DINOv2 scores")
    return list(map(score_value, values))


def mean(values):
    return math.fsum(values) / len(values)


def summarize(old, new, samples, seed):
    rng = Random(seed)
    draws = [rng.choices(range(len(SOURCES)), k=len(SOURCES)) for _ in range(samples)]
    rates = []
    paired = []
    source_pairs = []
    for style in ("all", *STYLES):
        labels = STYLES if style == "all" else (style,)
        means = {}
        for batch, tags, scores in (("old", OLD_RATES, old), ("new", NEW_RATES, new)):
            means[batch] = [mean([scores[source, tag, label] for tag, label in product(tags, labels)])
                            for source in SOURCES]
            for tag, nominal in tags.items():
                values = [scores[source, tag, label] for source, label in product(SOURCES, labels)]
                rates.append(dict(batch=batch, tag=tag, style=style, target_bpp=nominal,
                                  observations=len(values), mean_dinov2=mean(values)))
        differences = []
        for source, a, b in zip(SOURCES, means["old"], means["new"]):
            differences.append(b - a)
            source_pairs.append(dict(source=source, style=style, old_dinov2=a, new_dinov2=b,
                                     new_minus_old_dinov2=b-a))
        interval = quantiles([mean([differences[index] for index in draw]) for draw in draws],
                             n=1000, method="inclusive")
        paired.append(dict(style=style, sources=len(SOURCES), bootstrap_samples=samples, seed=seed,
                           old_dinov2=mean(means["old"]),
                           new_dinov2=mean(means["new"]), new_minus_old_dinov2=mean(differences),
                           ci_low=interval[24], ci_high=interval[974]))
    return rates, paired, source_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "manifest", "asset-root", "old-asset-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=WORKSPACE / "fr-r02/archive/kodak24")
    parser.add_argument("--old-input", type=Path,
                        help="Existing old scoring input CSV if the old assets use the mirrored paths")
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("--samples must be at least 2")
    try:
        repo = args.repo.resolve(strict=True)
        old, old_scores = archived_scores(args.archive.resolve(strict=True))
        new_root = args.asset_root.resolve(strict=True)
        old_root = args.old_asset_root.resolve(strict=True)
        new = load_inventory(args.manifest, NEW_RATES, new_root)
        source_digests = {key[0]: row["reference_sha256"] for key, row in old.items()}
        if any(row["reference_sha256"] != source_digests[key[0]] for key, row in new.items()):
            raise ValueError("Source SHA-256 mismatch between DINOv2 batches")
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=True)
        control_rows = [scoring_row(row, old_root) for row in control_assets(old, args.old_input)]
        values = run_official(repo, output / "controls", control_rows)
        controls = [dict(id=row_id(key), archived=old_scores[key], observed=value,
                         abs_difference=abs(value-old_scores[key]))
                    for key, value in zip(CONTROLS, values)]
        # Allow small differences across torch backends while catching preprocessing changes.
        if any(row["abs_difference"] > 1e-4 for row in controls):
            raise ValueError(f"DINOv2 positive controls differ from archive by more than 1e-4: {controls}")
        rows = [scoring_row(row, new_root) for row in new.values()]
        scores = dict(zip(new, run_official(repo, output, rows)))
        rates, paired, source_pairs = summarize(old_scores, scores, args.samples, args.seed)
        reports = {
            "positive_controls.csv": controls,
            "dinov2_rates.csv": rates,
            "dinov2_paired_intervals.csv": paired,
            "dinov2_source_pairs.csv": source_pairs,
            "dinov2_scores.csv": [
                dict(batch=batch, id=row_id(key), source=key[0], tag=key[1], style=key[2],
                     dinov2=value, image_sha256=inventory[key]["image_sha256"],
                     reference_sha256=inventory[key]["reference_sha256"])
                for batch, inventory, values in (("old", old, old_scores), ("new", new, scores))
                for key, value in values.items()
            ],
        }
        for name, report in reports.items():
            target = output / name
            temp = output / f".{name}.{os.getpid()}"
            try:
                with temp.open("x", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=report[0])
                    writer.writeheader()
                    writer.writerows(report)
                temp.replace(target)
            finally:
                temp.unlink(missing_ok=True)
    except (OSError, KeyError, TypeError, ValueError, csv.Error, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
