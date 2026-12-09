"""Audit the archived and reproduced S0 images and quantify any pixel differences."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


def check(manifest, rendered, output):
    with manifest.open(encoding="utf-8-sig") as stream:
        rows = {(r["source"], r["tag"], r["style"]): r for r in csv.DictReader(stream)}
    details = []
    for png in sorted(rendered.glob("*/*.png")):
        receipt = png.with_suffix(".json")
        if not receipt.exists():
            continue
        record = json.loads(receipt.read_text())
        key = tuple(record[c] for c in ("source", "tag", "style"))
        row = rows[key]
        originals = Path(row["image"])
        for f, expected in ((png, record["output_sha256"]), (originals, row["image_sha256"])):
            with f.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                    raise ValueError(f)
        with Image.open(png) as im, Image.open(originals) as original:
            a, b = np.asarray(im.convert("RGB")), np.asarray(original.convert("RGB"))
        if a.shape != b.shape:
            raise ValueError(png)
        diff = np.abs(a.astype("int16") - b)
        details.append(dict(source=key[0], tag=key[1], style=key[2],
                            equal_png=record["output_sha256"] == row["image_sha256"],
                            equal_rgb=not diff.any(), mean_abs_rgb_error=float(diff.mean()),
                            max_abs_rgb_error=int(diff.max())))
    if not details:
        raise ValueError("No rendered S0 image/receipt pairs yet")
    report = dict(rows=len(details), equal_png=sum(r["equal_png"] for r in details),
                  equal_rgb=sum(r["equal_rgb"] for r in details), comparisons=details)
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
    os.replace(tmp, output)
    print({k:v for k,v in report.items() if k!="comparisons"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("manifest", "rendered", "output"):
        p.add_argument("--"+flag, required=True, type=Path)
    args = p.parse_args()
    check(args.manifest, args.rendered, args.output)
