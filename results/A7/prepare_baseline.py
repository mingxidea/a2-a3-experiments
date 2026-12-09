"""Materialize the 12-rate manifest from the A4 and A6 checksum ledgers."""
import argparse
import csv
import hashlib
import os
from pathlib import Path


def build(work, cloud):
    a6 = work / "inputs"
    new = cloud / "A3-kodak24-lowrate-20261205"
    old = cloud / "A3-kodak24-new10-20261203"
    a4, = (cloud / "A4-style-topiq-r03-20261206/followup").glob("*/results/A4/kodak-final/evaluation/kodak24_8rate_full_metrics_r03.csv")
    ref = new / "results/reference"
    records = []
    keys = set()
    output = work / "stage0/manifest.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    for table in (a4, a6 / "a3_ultralow_points.csv"):
        with table.open(encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                source, style, tag = (row[col] for col in ("source", "style", "tag"))
                key = (source, style, tag)
                if key in keys:
                    raise ValueError(key)
                keys.add(key)
                if table != a4:
                    root = a6 / "images"
                elif tag in ("R020", "R055", "R120", "R160"):
                    root = old / ("stage-1b" if tag == "R160" else "stage-1a") / "out"
                else:
                    root = new / "results/render/out"
                image = root / f"{source}-{tag}" / f"{style}.png"
                reference = ref / f"{source}.png"
                for path, field in ((image, "image_sha256"), (reference, "reference_sha256")):
                    with path.open("rb") as file:
                        if hashlib.file_digest(file, "sha256").hexdigest() != row[field]:
                            raise ValueError(f"checksum mismatch: {path}")
                records.append({**{k: row[k] for k in ("source", "style", "tag", "image_sha256", "reference_sha256", "installed_bytes", "first_use_bytes")}, "image": str(image), "reference": str(reference)})
    if len(records) != 2880:
        raise ValueError(len(records))
    temp = output.with_suffix(".tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    os.replace(temp, output)
    print(f"{len(records)} verified image/reference pairs -> {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=Path("/root/a7"))
    parser.add_argument("--cloud", type=Path, default=Path("/root/cloud-storage"))
    args = parser.parse_args()
    build(args.work, args.cloud)
