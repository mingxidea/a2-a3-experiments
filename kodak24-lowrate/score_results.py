#!/usr/bin/env python3
"""Prepare and summarize the additional frozen-model Kodak24 scoring batch."""

import argparse
import csv
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import sys

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE / "style-topiq-r01-training"))
from topiq_kodak24_summary import RATES as OLD_RATES, SOURCES, STYLES

NEW_RATES = {"R015": .015, "R035": .035, "R080": .080, "R220": .220}
SCORE_FIELDS = tuple(f"prediction_{style}" for style in STYLES)
METRICS = ("installed_bytes", "first_use_bytes", "installed_bpp", "first_use_bpp",
           "nr_target_style_score", "fr_target_style_score", "fr_content_prediction",
           "nr_style_win_fraction", "fr_style_win_fraction")


def grid(rates):
    return tuple(product(SOURCES, rates, STYLES))


def check_grid(rows, rates, path):
    missing = set(grid(rates)) - rows.keys()
    extra = rows.keys() - set(grid(rates))
    if missing or extra:
        raise ValueError(f"{path}: {len(missing)} missing IDs and {len(extra)} extra IDs")


def row_id(key):
    source, tag, style = key
    return f"{source}-{tag}/{style}"


def verify_asset(root, name, digest, expected_size=None):
    relative = Path(name)
    path = (root / relative).resolve(strict=True)
    if relative.is_absolute() or not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Invalid asset: {name}")
    if expected_size is not None and path.stat().st_size != expected_size:
        raise ValueError(f"Wrong file size: {name}")
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    if checksum.hexdigest() != digest:
        raise ValueError(f"Wrong SHA-256: {name}")


def load_inventory(path, rates, root=None):
    inventory = {}
    references = {}
    checked = set()
    for row in json.loads(path.read_text(encoding="utf-8")):
        source, tag, style = key = row["source"], row["tag"], row["style"]
        if key in inventory or tag not in rates or row["target_bpp"] != rates[tag]:
            raise ValueError(f"Invalid inventory key or target rate: {key}")
        reference = row["reference"], row["reference_sha256"]
        if Path(reference[0]).stem != source or references.setdefault(source, reference) != reference:
            raise ValueError(f"Inconsistent reference for {source}")
        pixels = row["source_pixels"]
        if type(pixels) is not int or pixels <= 0 or pixels != row["width"] * row["height"]:
            raise ValueError(f"Invalid source pixel count: {key}")
        installed = row["installed_bytes"]
        if rates is OLD_RATES:
            # The old archive retained a full-precision bpp field rather than this byte count.
            first_use = round(row["first_use_bpp"] * pixels / 8)
        else:
            first_use = row["first_use_bytes"]
        if type(installed) is not int or type(first_use) is not int or not 0 < installed <= first_use:
            raise ValueError(f"Invalid delivered byte counts: {key}")
        for name, count in (("installed_bpp", installed), ("first_use_bpp", first_use)):
            actual = count * 8 / pixels
            if name in row and not math.isclose(row[name], actual, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Stored bpp disagrees with actual bytes: {key} {name}")
            row[name] = actual
        row["first_use_bytes"] = first_use
        if root is not None:
            assets = [
                (*reference, None),
                (row["image"], row["image_sha256"], None),
                (row["stream"], row["stream_sha256"], installed),
                (row["first_use_stream"], row["first_use_stream_sha256"], first_use),
            ]
            for asset in assets:
                if asset not in checked:
                    verify_asset(root, *asset)
                    checked.add(asset)
        inventory[key] = row
    check_grid(inventory, rates, path)
    if len({digest for _, digest in references.values()}) != len(SOURCES):
        raise ValueError(f"{path}: expected 24 distinct source references")
    return inventory


def score_input(inventory):
    return [dict(id=row_id(key), image=row["image"], reference=row["reference"], style=key[2])
            for key, row in inventory.items()]


def load_scores(path, inventory, content, check_paths):
    lookup = {row_id(key): key for key in inventory}
    values = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        required = {"id", "image", "reference", "style", *SCORE_FIELDS}
        if content:
            required.add("content_prediction")
        if len(set(header)) != len(header) or not required.issubset(header):
            raise ValueError(f"{path}: invalid score columns")
        for row in reader:
            key = lookup.get(row["id"])
            if None in row or None in row.values() or key is None or key in values or row["style"] != key[2]:
                raise ValueError(f"{path}:{reader.line_num}: invalid or duplicate score ID")
            if check_paths and any(row[name] != inventory[key][name] for name in ("image", "reference")):
                raise ValueError(f"{path}:{reader.line_num}: score paths disagree with inventory")
            fields = (*SCORE_FIELDS, "content_prediction") if content else SCORE_FIELDS
            scores = {field: float(row[field]) for field in fields}
            if not all(0 <= score <= 1 for score in scores.values()):
                raise ValueError(f"{path}:{reader.line_num}: invalid score")
            values[key] = scores
    if values.keys() != inventory.keys():
        raise ValueError(f"{path}: missing score IDs")
    return values


def merge(inventory, nr, fr):
    records = {}
    for key, asset in inventory.items():
        source, tag, style = key
        field = f"prediction_{style}"
        record = {name: asset[name] for name in ("image", "reference", "image_sha256", "reference_sha256",
                                                 "target_bpp", *METRICS[:4])}
        record.update(source=source, tag=tag, style=style, id=row_id(key))
        record["fr_content_prediction"] = fr[key]["content_prediction"]
        for model, scores in (("nr", nr), ("fr", fr)):
            target = scores[key][field]
            alternatives = [scores[source, tag, alternative][field]
                            for alternative in STYLES if alternative != style]
            record[f"{model}_target_style_score"] = target
            record[f"{model}_style_win_fraction"] = sum(
                (target > value) + 0.5 * (target == value) for value in alternatives
            ) / len(alternatives)
            record.update({f"{model}_{head}": scores[key][head] for head in SCORE_FIELDS})
        records[key] = record
    return records


def averages(rows):
    return {metric: math.fsum(row[metric] for row in rows) / len(rows) for metric in METRICS}


def rate_summary(records, rates):
    return [dict(tag=tag, style=style, observations=len(rows), **averages(rows))
            for tag, style in product(rates, ("all", *STYLES))
            if (rows := [row for (_, rate, label), row in records.items()
                         if rate == tag and (style == "all" or label == style)])]


def source_pairs(new, old):
    records = []
    for source, style in product(SOURCES, ("all", *STYLES)):
        selected_styles = STYLES if style == "all" else (style,)
        groups = {}
        pair = dict(source=source, style=style)
        for batch, rates, rows in (("old", OLD_RATES, old), ("new", NEW_RATES, new)):
            group = [rows[source, tag, label] for tag, label in product(rates, selected_styles)]
            groups[batch] = averages(group)
            pair[f"{batch}_observations"] = len(group)
        for metric in METRICS:
            pair[f"old_{metric}"] = groups["old"][metric]
            pair[f"new_{metric}"] = groups["new"][metric]
            pair[f"new_minus_old_{metric}"] = groups["new"][metric] - groups["old"][metric]
        records.append(pair)
    return records


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Verify the new assets and create scoring input")
    summarize = commands.add_parser("summarize", help="Join predictions and compare with the old batch")
    for command in (prepare, summarize):
        for name in ("manifest", "asset-root", "output"):
            command.add_argument(f"--{name}", type=Path, required=True)
    for name in ("nr", "fr", "old-manifest", "old-nr", "old-fr"):
        summarize.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    try:
        inventory = load_inventory(args.manifest, NEW_RATES, args.asset_root.resolve(strict=True))
        if args.command == "prepare":
            write_csv(args.output, score_input(inventory))
            return
        old = load_inventory(args.old_manifest, OLD_RATES)
        old_digests = {key[0]: row["reference_sha256"] for key, row in old.items()}
        if any(old_digests[key[0]] != row["reference_sha256"] for key, row in inventory.items()):
            raise ValueError("New and old batches use different Kodak source images")
        new_records = merge(inventory, load_scores(args.nr, inventory, False, True),
                            load_scores(args.fr, inventory, True, True))
        old_records = merge(old, load_scores(args.old_nr, old, False, False),
                            load_scores(args.old_fr, old, True, False))
        args.output.mkdir()
        write_csv(args.output / "scores.csv", list(new_records.values()))
        write_csv(args.output / "rate_summary.csv",
                  rate_summary(old_records, OLD_RATES) + rate_summary(new_records, NEW_RATES))
        write_csv(args.output / "source_pairs.csv", source_pairs(new_records, old_records))
    except (OSError, TypeError, KeyError, ValueError, csv.Error) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
