"""Validate the native RDEIC bitstreams and score the independently decoded images."""
import argparse
import csv
import json
from statistics import mean
import sys

from codec import RESULTS, ROOT, sha

sys.path[:0] = [str(ROOT / "work/kodak-nr/liqe/vendor"), str(ROOT / "work/weekly-1210-fr/upstream/stage0")]
from baseline import pixels, rgb, write_rows


def stage(mode, count):
    table = RESULTS / f"{mode}.csv"
    with table.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    receipt = json.loads((RESULTS / f"{mode}-receipt.json").read_text(encoding="utf-8"))
    if len(rows) != count or receipt["rows"] != count or receipt["table_sha256"] != sha(table):
        raise ValueError(f"Failed row/receipt verification for {mode}")
    return rows, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=24)
    args = parser.parse_args()
    encoded, a = stage("encode", args.count)
    decoded, b = stage("decode", args.count)
    pins = ("official_commit", "wrapper_sha256", "checkpoints", "ans_sha256", "torchac_sha256",
            "seed_per_image", "torch")
    if a["pid"] == b["pid"] or any(a[k] != b[k] for k in pins):
        raise ValueError("Encode and decode processes do not match runtime pins")
    if a.get("entropy_device", a["device"]) != b.get("entropy_device", b["device"]):
        raise ValueError("Encode/decode entropy device mismatch")
    rows = []
    paths = ("reference", "image", "stream")
    for idx, (original, recovered) in enumerate(zip(encoded, decoded), start=1):
        row = {k: v for k, v in original.items() if k != "seconds"}
        row.update(image=recovered["image"], image_sha256=recovered["image_sha256"],
                   encode_seconds=original["seconds"], decode_seconds=recovered["seconds"])
        common = ("source", "setting", "width", "height", "stream", "stream_sha256", "stream_bytes", "bpp")
        if row["source"] != f"kodim{idx:02}" or any(row[k] != recovered[k] for k in common):
            raise ValueError(f"Encode and decode table mismatch at {idx}")
        if any(sha(ROOT/row[k]) != row[f"{k}_sha256"] for k in paths):
            raise ValueError(f"File hash mismatch at {idx}")
        width, height, size = (int(row[k]) for k in ("width", "height", "stream_bytes"))
        if (ROOT/row["stream"]).stat().st_size != size or float(row["bpp"]) != size*8/(height*width):
            raise ValueError(f"Byte count or bpp mismatch at {idx}")
        recon = rgb(ROOT/row["image"])
        if recon.shape != (height, width, 3):
            raise ValueError(f"Incorrect image dimensions at {idx}")
        row.update(pixels(recon, rgb(ROOT/row["reference"])))
        rows.append(row)
    columns = ("stream_bytes", "bpp", "psnr_db", "ssim", "encode_seconds", "decode_seconds")
    write_rows(RESULTS/"per-image.csv", rows)
    write_rows(RESULTS/"summary.csv", [dict(
        codec="RDEIC", setting=rows[0]["setting"], images=len(rows),
        **{key: mean(float(row[key]) for row in rows) for key in columns},
    )])


if __name__ == "__main__":
    main()
