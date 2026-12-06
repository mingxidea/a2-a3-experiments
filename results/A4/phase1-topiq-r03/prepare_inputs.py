"""Build an A4 train/dev manifest from the pinned R01 tables, without using held-out scores."""
import argparse
from collections import Counter
import csv
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re


MAIN = ("Vector", "Pop_Art", "LEGO", "Line", "Poly", "Origami", "Oil_Painting",
        "3D_Chibi", "Rick_Morty", "Ghibli")
AUX = ("American_Cartoon", "Chinese_Ink", "Clay_Toy", "Fabric", "Irasutoya", "Jojo",
       "Macaron", "Paper_Cutting", "Picasso", "Pixel", "Snoopy", "Van_Gogh")
CALIBRATED = {"3D_Chibi", "Chinese_Ink", "Ghibli", "LEGO", "Line", "Oil_Painting",
              "Origami", "Pixel", "Pop_Art", "Vector"}
TABLES = {
    "image-index.csv": "4c475a0d09d64f9cb3a01d0f9c7752d9ef406f35f703e25c31be39f1f307a514",
    "ratings.csv": "0fd8940500e4d3b07cc3e21b15767187f62abc548b39a033bf93b48bb9a25a6a",
    "ratings_derived_reconstructed.csv": "f28a44efd91dc67f468cece3a41232660d06c8ea2971576ad9a91a662e4dac9e",
}


def table(path, permitted=None):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TABLES[path.name]:
        raise ValueError(f"Unexpected pinned table SHA-256: {path}")
    result = {}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True):
        key = row["id"]
        if permitted is not None and key not in permitted:
            continue
        if not key or key in result:
            raise ValueError(f"Empty or duplicate ID in {path}")
        result[key] = row
    if permitted is not None and result.keys() != permitted:
        raise ValueError(f"Missing approved IDs in {path}")
    return result


def build(repo, adjusted):
    base = repo / "results/style-modeling-data/dataset/omni"
    index = table(base / "image-index.csv")
    groups, hashes = {}, {}
    for row in index.values():
        split = row["training_split"]
        group = row["group"]
        if not group or groups.setdefault(group, split) != split:
            raise ValueError("Content group crosses splits")
        for role in ("target", "reference"):
            digest = row[role + "_sha256"]
            if not re.fullmatch("[0-9a-f]{64}", digest) or hashes.setdefault(digest, split) != split:
                raise ValueError("Image SHA-256 crosses splits")
    ids = {key for key, row in index.items() if row["training_split"] in {"train", "dev"}}
    original = table(base / "ratings.csv", ids)
    weighted = table(adjusted, ids)
    splits = {"train": [], "dev": []}
    changes = Counter()
    for key in sorted(ids):
        source = index[key]
        split = source["training_split"]
        before, after = original[key], weighted[key]
        if before["path"] != source["target_path"] or after["path"] != source["target_path"]:
            raise ValueError(f"Ratings path mismatch for {key}")
        row = {k: source[k] for k in ("id", "group", "author_style", "training_split")}
        for role in ("target", "reference"):
            path = PurePosixPath(source[role + "_path"])
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Unsafe asset path for {key}")
            for field in ("_path", "_sha256", "_url", "_bytes"):
                name = role + field
                row[name] = int(source[name]) if field == "_bytes" else source[name]
        scores = []
        for style in (*MAIN, *(AUX if split == "train" else ())):
            a, b = Decimal(before[style]), Decimal(after[style])
            expected = max(Decimal(1), a - Decimal(".25")) if (
                style == "Oil_Painting" and source["author_style"] in CALIBRATED) else a
            if not (1 <= a <= 10 and 1 <= b <= 10 and b == expected):
                raise ValueError(f"Unexpected {style} label for {key}")
            changes[split] += a != b
            scores.append(float((b - 1) / 9))
        row["scores"] = scores[:len(MAIN)]
        if split == "train":
            row["aux_scores"] = scores[len(MAIN):]
        splits[split].append(row)
    counts = {s: len(v) for s, v in splits.items()}
    group_counts = {s: len({r["group"] for r in v}) for s, v in splits.items()}
    if (counts != {"train": 1529, "dev": 429} or group_counts != {"train": 1070, "dev": 267}
            or changes != {"train": 655, "dev": 179}):
        raise ValueError(f"Unexpected split or calibration counts: {counts} {group_counts} {changes}")
    return dict(schema=1, revision="cf686308fca429bbd9e042c56f3af7f981dcfe65",
                styles=MAIN, auxiliary_styles=AUX, source_sha256=TABLES, counts=counts,
                groups=group_counts, adjusted_cells=dict(changes), splits=splits)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--ratings", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    payload = build(args.repo, args.ratings)
    data = (json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
    if args.output.exists():
        if args.output.read_bytes() != data:
            raise ValueError("Existing manifest has a different digest")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as stream:
            stream.write(data)
    print(json.dumps(dict(sha256=hashlib.sha256(data).hexdigest(), counts=payload["counts"],
                          groups=payload["groups"], changed=payload["adjusted_cells"])))


if __name__ == "__main__":
    main()
