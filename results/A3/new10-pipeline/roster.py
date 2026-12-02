"""Freeze the new ten style roster and reconcile the historical eligibility evidence."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OMNI = ROOT / "results/style-modeling-data/dataset/omni"
STYLES = ("Vector", "Pop_Art", "LEGO", "Line", "Poly", "Origami", "Oil_Painting",
          "3D_Chibi", "Rick_Morty", "Ghibli")
HISTORICAL = {"Pop_Art", "Line", "Poly", "Oil_Painting", "Rick_Morty"}
SOURCES = ("kodim03", "kodim13", "kodim23")
TAGS = ("R020", "R035", "R055", "R080", "R120", "R160", "R220")
SPLITS = {"train": 1529, "dev": 429, "selection": 314, "test": 333}


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def output(name, rows):
    with (HERE / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def main():
    a2 = defaultdict(list)
    for row in csv_rows(ROOT / "results/A2/per-image.csv"):
        a2[row["style"]].append(row)
    groups, pinned_image_splits = {}, {}
    split = {r["id"]: r for r in csv_rows(OMNI / "phase2-split.csv")}
    index = {r["id"]: r for r in csv_rows(OMNI / "image-index.csv")}
    rating = csv_rows(OMNI / "ratings.csv")
    assert len(rating) == len({r["id"] for r in rating}) == len(split) == len(index) == 2605
    assert Counter(r["split"] for r in split.values()) == {"train": 1958, "val": 314, "test": 333}
    assert Counter(r["training_split"] for r in index.values()) == SPLITS
    coarse = {"train": "train", "dev": "train", "selection": "val", "test": "test"}
    pair = {r["id"]: r for r in csv_rows(OMNI / "source_pairs.csv")}
    assert len(pair) == len(index) and set(pair) == set(index) == set(split)
    for r in rating:
        key = r["id"]
        assigned = split[key]
        meta, original = index[key], pair[key]
        assert r["style"] == assigned["style"] and r["path"] == assigned["path"] == meta["target_path"]
        assert (assigned["group"], assigned["split"]) == (meta["group"], coarse[meta["training_split"]])
        assert groups.setdefault(meta["group"], meta["training_split"]) == meta["training_split"]
        assert original["target_sha256"] == meta["target_sha256"]
        assert original["source_sha256"] == meta["reference_sha256"]
        for role in ("target_sha256", "reference_sha256"):
            assert pinned_image_splits.setdefault(meta[role], meta["training_split"]) == meta["training_split"]
        assert all(1 <= int(r[s]) <= 10 for s in STYLES)
    kodak = ROOT / "experiments/kodak_style_routes/full24/input/sources"
    kodak_shas = {hashlib.sha256((kodak / f"kodim{i:02}.png").read_bytes()).hexdigest()
                  for i in range(1, 25)}
    assert kodak_shas.isdisjoint(pinned_image_splits)
    result = []
    for style in STYLES:
        rows = a2[style]
        assert len(rows) == len({r["source"] for r in rows}) == 24
        top1 = sum(int(r["target_rank"]) == 1 for r in rows)
        liqe = mean(float(r["liqe"]) for r in rows)
        qrealign = mean(float(r["qrealign"]) for r in rows)
        result.append(dict(style=style, count=len(rows), csd_top1=top1, liqe=liqe, qrealign=qrealign,
                           top1_pass=top1 >= 14, liqe_pass=liqe >= 3.4, qrealign_pass=qrealign >= .85,
                           all_pass=top1 >= 14 and liqe >= 3.4 and qrealign >= .85,
                           historical_receiver_labels=style in HISTORICAL,
                           persona_ratings=len(rating),
                           author_style_rows=sum(r["style"] == style for r in rating)))
    output("roster_gate.csv", result)
    result_json = dict(styles=STYLES, appendix_only=["Pixel"], all_a2_gates_pass=all(r["all_pass"] for r in result),
                       groups=len(groups), frozen_rows=SPLITS, rating_targets=len(STYLES)*len(rating),
                       unique_image_hashes=len(pinned_image_splits), cross_split_hashes=0,
                       kodak_originals_checked=len(kodak_shas), exact_kodak_original_hash_overlap=0)
    (HERE / "roster.json").write_text(json.dumps(result_json, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result_json))


if __name__ == "__main__":
    main()
