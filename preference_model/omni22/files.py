"""OmniConsistency file formats and input integrity checks."""
from __future__ import annotations

import csv
from pathlib import Path
import os
from tempfile import NamedTemporaryFile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "work" / "omni22"
OUTPUT = ROOT / "results" / "omni22"
N_IMAGES = 2605
N_RATERS = 22
IMAGE_FIELDS = ["index", "id", "style", "group", "split", "path"]


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def read_order(work):
    rows = read_csv(work / "order.csv")
    indices = [int(row["index"]) for row in rows]
    if len(indices) != N_IMAGES or sorted(indices) != list(range(1, N_IMAGES + 1)):
        raise ValueError(f"Image order must contain each index 1 through {N_IMAGES} once")
    for field in ["id", "path"]:
        values = [row[field] for row in rows]
        if len(set(values)) != len(rows) or not all(values):
            raise ValueError(f"Order file has missing or duplicate {field}")
    return sorted(rows, key=lambda row: int(row["index"]))


def read_dataset(work):
    order = read_order(work)
    rows = read_csv(work / "manifest.csv")
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows) or set(by_id) != {row["id"] for row in order}:
        raise ValueError("Manifest and image order must have the same unique image IDs")
    grouped = {}
    ordered = []
    for item in order:
        row = by_id[item["id"]]
        if resolve_image(row["path"], work) != resolve_image(item["path"], work):
            raise ValueError(f"Order and manifest disagree on path for {row['id']}")
        group, split = row["group"], row["split"]
        if not group or split not in {"train", "val", "test"}:
            raise ValueError(f"Malformed group or split for {row['id']}")
        if grouped.setdefault(group, split) != split:
            raise ValueError(f"Group leaks across splits: {group}")
        ordered.append({**row, "index": item["index"]})
    if set(grouped.values()) != {"train", "val", "test"}:
        raise ValueError("Manifest must contain all three splits")
    raters = sorted({row["style"] for row in ordered})
    if len(raters) != N_RATERS or any(not r or Path(r).name != r or r in {".", ".."} for r in raters):
        raise ValueError(f"Manifest must contain {N_RATERS} valid official styles")
    return ordered, raters


def resolve_image(value, work):
    path = Path(value)
    if path.is_absolute():
        return path.resolve()
    project_path = ROOT / path
    if path.parts[:2] == ("work", "omni22") or project_path.exists():
        return project_path.resolve()
    return (work / path).resolve()


def rating_matrix(output, raters, image_positions):
    """Read scores in anonymous index order and return the selected rows."""
    matrix = np.empty((len(image_positions), len(raters)), dtype=np.int8)
    for j, rater in enumerate(raters):
        file = output / "ratings" / f"{rater}.txt"
        tokens = file.read_text(encoding="utf-8-sig").split()
        if len(tokens) != N_IMAGES:
            raise ValueError(f"{file} has {len(tokens)} entries, expected {N_IMAGES}")
        for i, pos in enumerate(image_positions):
            token = tokens[pos]
            if token not in RANGE_TOKENS:
                raise ValueError(f"{file} has an invalid 1–10 score for image index {pos + 1}")
            matrix[i, j] = int(token)
    return matrix


RANGE_TOKENS = {str(i) for i in range(1, 11)}


def atomic_savez(path, **kwargs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
        temporary = Path(file.name)
    try:
        with temporary.open("wb") as file:
            np.savez_compressed(file, **kwargs)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, newline="", encoding="utf-8-sig",
                            prefix=f".{path.name}.", delete=False) as file:
        temporary = Path(file.name)
        try:
            writer = csv.writer(file)
            writer.writerow(fields)
            writer.writerows(rows)
            file.close()
            os.replace(temporary, path)
        finally:
            file.close()
            temporary.unlink(missing_ok=True)
