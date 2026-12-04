"""Validate weighted OmniConsistency labels and load frozen train/dev rows."""

import argparse
from collections import Counter
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import io
import json
from pathlib import Path
import re


OMNI = Path("results/style-modeling-data/dataset/omni")
STYLES = (
    "Vector", "Pop_Art", "LEGO", "Line", "Poly", "Origami", "Oil_Painting",
    "3D_Chibi", "Rick_Morty", "Ghibli",
)
RATING_COLUMNS = (
    "3D_Chibi", "American_Cartoon", "Chinese_Ink", "Clay_Toy", "Fabric",
    "Ghibli", "Irasutoya", "Jojo", "LEGO", "Line", "Macaron", "Oil_Painting",
    "Origami", "Paper_Cutting", "Picasso", "Pixel", "Poly", "Pop_Art",
    "Rick_Morty", "Snoopy", "Van_Gogh", "Vector",
)
RATING_METADATA = {
    "index": "anonymous_id", "style": "author_style", "group": "phase1_group",
    "split": "phase1_split", "path": "target_path",
}
COUNTS = {"train": 1529, "dev": 429, "selection": 314, "test": 333}
GROUP_COUNTS = {"train": 1070, "dev": 267, "selection": 244, "test": 256}
PHASE2 = {"train": "train", "dev": "train", "selection": "val", "test": "test"}
R01_AUTHOR_STYLES = frozenset({
    "3D_Chibi", "Chinese_Ink", "Ghibli", "LEGO", "Line", "Oil_Painting",
    "Origami", "Pixel", "Pop_Art", "Vector",
})
R01_SHA256 = "4938829821b5f99a1b8033ebd82528b77cca7a73610aae4ba4f2c13a31defd07"
RECONSTRUCTED_R01_SHA256 = "f28a44efd91dc67f468cece3a41232660d06c8ea2971576ad9a91a662e4dac9e"

# Hashes of the parsed tables at 8996816, independent of BOM, line endings,
# quoting, and row order. Raw input hashes are also recorded in each run.
FROZEN_TABLES = {
    "image-index.csv": "cec85a4f986f138dc74a0ce0000863b4aaae7e077a2fb5e65c113969d465c6b9",
    "phase2-split.csv": "8c0b717348ce293ee0517e9032efeeaa177dbfae9f7bd3332d80870dc1310267",
    "source_pairs.csv": "84d4994c03ba52e9dc216f68b790c25a7d8be343ca092643768720756e2fbade",
    "ratings.csv": "cd347fe757b386950c206aff0bb0754c41e3e28c90530c260dadddfed2e377b6",
}
SHA256 = re.compile(r"[0-9a-f]{64}")


def read_table(path):
    raw = path.read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    fields = reader.fieldnames or []
    if "id" not in fields or len(fields) != len(set(fields)) or "" in fields:
        raise ValueError(f"{path.name}: missing ID column, duplicate columns, or empty header")
    rows = {}
    for row in reader:
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"{path.name}: wrong number of fields at line {reader.line_num}")
        item_id = row["id"]
        if not item_id or item_id in rows:
            raise ValueError(f"{path.name}: empty or duplicate ID at line {reader.line_num}")
        rows[item_id] = row
    return set(fields), rows, hashlib.sha256(raw).hexdigest()


def table_digest(rows):
    serialized = json.dumps(rows, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def score(text, item_id, style, source):
    try:
        value = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError(f"{source}: invalid score for {item_id}, {style}") from exc
    if not value.is_finite() or not 1 <= value <= 10:
        raise ValueError(f"{source}: score outside [1, 10] for {item_id}, {style}")
    return value


def validate_pair(row, phase2, pair, original, groups, hashes):
    item_id = row["id"]
    split = row["training_split"]
    if (row["phase2_split"] != PHASE2[split]
            or phase2["split"] != PHASE2[split]
            or phase2["group"] != row["group"]
            or phase2["style"] != row["author_style"]
            or phase2["path"] != row["target_path"]):
        raise ValueError(f"Frozen phase 2 crosswalk mismatch for {item_id}")
    if (pair["src_id"] != item_id.replace("/tar/", "/src/")
            or pair["target_sha256"] != row["target_sha256"]
            or pair["source_sha256"] != row["reference_sha256"]):
        raise ValueError(f"Frozen target/reference pair mismatch for {item_id}")
    if any(original[field] != row[key] for field, key in RATING_METADATA.items()):
        raise ValueError(f"Original ratings metadata mismatch for {item_id}")
    if not row["group"] or groups.setdefault(row["group"], split) != split:
        raise ValueError(f"Content group crosses frozen splits for {item_id}")
    for digest in (row["target_sha256"], row["reference_sha256"]):
        if not SHA256.fullmatch(digest) or hashes.setdefault(digest, split) != split:
            raise ValueError(f"Invalid image hash or hash crosses frozen splits for {item_id}")


def load_rows(repo, ratings, *, expected_sha256=None):
    """Return train/dev only, with normalized scores and an aggregate audit."""
    if expected_sha256 is not None:
        expected_sha256 = expected_sha256.lower()
        if not SHA256.fullmatch(expected_sha256):
            raise ValueError("Expected ratings SHA-256 must contain exactly 64 hexadecimal digits")
    use_r01 = expected_sha256 in (None, R01_SHA256, RECONSTRUCTED_R01_SHA256)

    om = Path(repo) / OMNI
    input_sha256 = {}
    tables = {}
    for name, expected in FROZEN_TABLES.items():
        _, table, digest = read_table(om / name)
        if table_digest(table) != expected:
            raise ValueError(f"{name}: parsed data differs from frozen repository input")
        input_sha256[name] = digest
        tables[name] = table

    index = tables["image-index.csv"]
    original = tables["ratings.csv"]
    weighted_fields, weighted, weighted_sha = read_table(Path(ratings))
    input_sha256["weighted_ratings.csv"] = weighted_sha
    if expected_sha256 is not None and weighted_sha != expected_sha256:
        raise ValueError("Weighted ratings SHA-256 differs from the expected checksum")
    if weighted_fields != {"id", *RATING_METADATA, *RATING_COLUMNS}:
        raise ValueError("Weighted ratings columns differ from the frozen ratings schema")
    for name, table in {**tables, "weighted ratings": weighted}.items():
        if table.keys() != index.keys():
            raise ValueError(f"{name}: image ID set differs from the frozen index")
    split_counts = Counter(row["training_split"] for row in index.values())
    if split_counts != COUNTS:
        raise ValueError("Index counts differ from the frozen four-way split")

    groups, hashes = {}, {}
    rows = {"train": [], "dev": []}
    changes_by_split = dict.fromkeys(COUNTS, 0)
    changes_by_style = dict.fromkeys(RATING_COLUMNS, 0)
    eligible_rows = 0
    for item_id, row in sorted(index.items()):
        before, after = original[item_id], weighted[item_id]
        validate_pair(row, tables["phase2-split.csv"][item_id],
                      tables["source_pairs.csv"][item_id], before, groups, hashes)
        if any(before[field] != after[field] for field in RATING_METADATA):
            raise ValueError(f"Weighted ratings changed metadata for {item_id}")
        split = row["training_split"]
        eligible = split in rows and row["author_style"] in R01_AUTHOR_STYLES
        eligible_rows += eligible
        scores = {}
        for style in RATING_COLUMNS:
            baseline = score(before[style], item_id, style, "Original ratings")
            updated = score(after[style], item_id, style, "Weighted ratings")
            if split not in rows and updated != baseline:
                raise ValueError(f"Weighted ratings changed a frozen holdout label for {item_id}, {style}")
            if use_r01:
                expected = (max(Decimal(1), baseline - Decimal("0.25"))
                            if eligible and style == "Oil_Painting" else baseline)
                if updated != expected:
                    raise ValueError(
                        f"Weighted ratings differ from approved R01 for {item_id}, {style}. "
                        "Use the verified R01 table or specify the checksum of an approved revision."
                    )
            if updated != baseline:
                changes_by_split[split] += 1
                changes_by_style[style] += 1
            scores[style] = updated
        if split in rows:
            rows[split].append(dict(row, scores=[float((scores[style] - 1) / 9) for style in STYLES]))

    group_counts = Counter(groups.values())
    if group_counts != GROUP_COUNTS:
        raise ValueError("Content group counts differ from the frozen four-way split")
    model_score_changes = sum(changes_by_style[style] for style in STYLES)
    if not model_score_changes:
        raise ValueError("Weighted ratings leave every trained style score at its unweighted baseline")
    if use_r01 and (eligible_rows != 852 or model_score_changes != 834):
        raise ValueError("R01 eligibility or changed score count differs from the verified correction")

    return rows, {
        "label_scope": "R01" if use_r01 else "checksum-authorized-revision",
        "input_sha256": input_sha256,
        "canonical_r01_sha256": R01_SHA256,
        "canonical_r01_bytes_match": weighted_sha == R01_SHA256,
        "split_counts": dict(split_counts),
        "group_counts": dict(group_counts),
        "cross_split_groups": 0,
        "cross_split_hashes": 0,
        "training_splits": list(rows),
        "styles": list(STYLES),
        "changed_cells": sum(changes_by_split.values()),
        "changes_by_split": changes_by_split,
        "changes_by_style": changes_by_style,
        "r01_eligible_rows": eligible_rows if use_r01 else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--ratings", type=Path, required=True)
    parser.add_argument("--expected-sha256")
    args = parser.parse_args()
    try:
        _, audit = load_rows(args.repo, args.ratings, expected_sha256=args.expected_sha256)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"Data audit failed: {exc}\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
