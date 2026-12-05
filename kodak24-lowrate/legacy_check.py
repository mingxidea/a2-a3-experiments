#!/usr/bin/env python3
"""Verify the old Kodak24 mirror and compare rescored frozen-model outputs."""

import argparse
import csv
import json
import math
from pathlib import Path

from dinov2_scores import archived_scores
from score_results import SCORE_FIELDS, WORKSPACE, load_scores, row_id, verify_asset


def verify_mirror(path, root, inventory):
    identities = {row_id(key): key for key in inventory}
    mirror = {}
    checked = {"image": set(), "reference": set()}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        if not {"id", "image", "reference", "style"}.issubset(header) or len(set(header)) != len(header):
            raise ValueError("Invalid legacy input columns")
        for row in reader:
            key = identities.get(row["id"])
            if key is None or key in mirror or row["style"] != key[2] or None in row or None in row.values():
                raise ValueError(f"{path}:{reader.line_num}: invalid or duplicate row")
            for field in checked:
                asset = row[field], inventory[key][f"{field}_sha256"]
                if asset not in checked[field]:
                    verify_asset(root, *asset)
                    checked[field].add(asset)
            mirror[key] = row
    if mirror.keys() != inventory.keys():
        raise ValueError("Legacy input does not cover the complete Kodak24 inventory")
    if len(checked["reference"]) != len({key[0] for key in inventory}):
        raise ValueError("Expected one mirror path per Kodak source")
    return mirror, {field: len(assets) for field, assets in checked.items()}


def summarize(values):
    return dict(n=len(values), max_abs_error=max(values),
                mean_abs_error=math.fsum(values) / len(values))


def target_scores(path, scores):
    targets = {row_id(key): heads[f"prediction_{key[2]}"] for key, heads in scores.items()}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if "target_style_score" in reader.fieldnames:
            targets = {row["id"]: float(row["target_style_score"]) for row in reader}
    if not all(0 <= score <= 1 for score in targets.values()):
        raise ValueError(f"{path}: invalid target style score")
    return targets


def compare(path, history, mirror, content):
    actual = load_scores(path, mirror, content, True)
    previous = load_scores(history, mirror, content, True)
    by_head = {head: [abs(actual[key][head] - previous[key][head]) for key in mirror]
               for head in SCORE_FIELDS}
    actual_targets = target_scores(path, actual)
    previous_targets = target_scores(history, previous)
    result = {
        "all_style_heads": summarize([error for errors in by_head.values() for error in errors]),
        "by_style_head": {head.removeprefix("prediction_"): summarize(errors)
                          for head, errors in by_head.items()},
        "target_style_score": summarize([abs(actual_targets[key] - previous_targets[key])
                                         for key in actual_targets]),
    }
    if content:
        result["content_prediction"] = summarize([abs(actual[key]["content_prediction"]
                                                       - previous[key]["content_prediction"])
                                                    for key in mirror])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=WORKSPACE / "results-r01/kodak24-input.csv")
    parser.add_argument("--asset-root", type=Path, default=Path("/root/cloud-storage"))
    parser.add_argument("--archive", type=Path, default=WORKSPACE / "fr-r02/archive/kodak24")
    parser.add_argument("--nr", type=Path)
    parser.add_argument("--fr", type=Path)
    parser.add_argument("--historical-nr", type=Path, default=WORKSPACE / "results-r01/kodak24/nr.csv")
    parser.add_argument("--historical-fr", type=Path, default=WORKSPACE / "results-fr-r02/Kodak24-FR.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.nr is None) != (args.fr is None):
        parser.error("Provide both --nr and --fr to compare scores")
    try:
        inventory, _ = archived_scores(args.archive.resolve(strict=True))
        mirror, distinct = verify_mirror(args.input, args.asset_root.resolve(strict=True), inventory)
        report = {"observations": len(mirror), "verified_distinct_files": distinct}
        if args.nr is not None:
            report["nr"] = compare(args.nr, args.historical_nr, mirror, False)
            report["fr"] = compare(args.fr, args.historical_fr, mirror, True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
