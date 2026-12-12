"""Verify the separate decode and score native-RGB PNGs against Kodak sources."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import sys

from codec import digest, csv_write, REPO, OUTPUT, SETTINGS, HEADER, CRC

sys.path[:0] = [
    str(REPO / "work/kodak-nr/liqe/vendor"),
    str(REPO / "work/weekly-1210-fr/upstream/stage0"),
]
from baseline import pixels, rgb


def load(directory, mode):
    table = directory / f"{mode}.csv"
    receipt = json.loads((directory / f"{mode}-receipt.json").read_text(encoding="utf-8"))
    with table.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if digest(table) != receipt["table_sha256"] or len(rows) != receipt["rows"]:
        raise ValueError(f"Receipt does not match {table}")
    return rows, receipt


def relative(path):
    return path.resolve().relative_to(REPO).as_posix()


def verified_rows(setting, count):
    directory = OUTPUT / setting
    encoded, a = load(directory, "encode")
    decoded, b = load(directory, "decode")
    for key in ("official_commit", "weights_sha256", "ans_sha256", "wrapper_sha256"):
        if a[key] != b[key]:
            raise ValueError(f"Mismatched {key} for {setting}")
    if a["pid"] == b["pid"] or len(encoded) != len(decoded) or len(encoded) != count:
        raise ValueError(f"Unexpected processes or counts for {setting}")
    for index, (original, recovered) in enumerate(zip(encoded, decoded), start=1):
        key_fields = ("codec", "setting", "source", "width", "height", "bpp", "stream",
                      "stream_sha256", "stream_bytes", "latent_bytes", "hyper_bytes", "container_bytes")
        if (any(original[key] != recovered[key] for key in key_fields)
                or original["source"] != f"kodim{index:02}" or original["setting"] != setting):
            raise ValueError(f"Cannot align encode/decode {setting} row {index}")
        width, height, size = (int(original[key]) for key in ("width", "height", "stream_bytes"))
        stream, image, reference = (
            Path(original["stream"]), Path(recovered["image"]), Path(original["reference"])
        )
        if (any(digest(path) != row[field] for path, row, field in (
                (stream, original, "stream_sha256"), (image, recovered, "image_sha256"),
                (reference, original, "reference_sha256")))
                or stream.stat().st_size != size
                or int(original["latent_bytes"]) + int(original["hyper_bytes"]) + HEADER.size + CRC.size != size
                or float(original["bpp"]) != size * 8 / (height * width)):
            raise ValueError(f"File identity or byte-count failure at {stream}")
        image_array, reference_array = rgb(image), rgb(reference)
        if image_array.shape != (height, width, 3):
            raise ValueError(f"PNG dimension mismatch at {image}")
        yield dict(**original, **{k: recovered[k] for k in ("image", "image_sha256", "decode_seconds")}) | {
            "image": relative(image), "reference": relative(reference), "stream": relative(stream),
            **pixels(image_array, reference_array),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("settings", choices=SETTINGS, nargs="+")
    parser.add_argument("--count", type=int, default=24)
    args = parser.parse_args()
    all_rows, summaries = [], []
    for setting in args.settings:
        rows = list(verified_rows(setting, args.count))
        fields = ("stream_bytes", "bpp", "psnr_db", "ssim", "encode_seconds", "decode_seconds")
        summaries.append(dict(codec="MS-ILLM", setting=setting, nominal_bpp=rows[0]["nominal_bpp"],
                              images=len(rows), **{k: mean(float(r[k]) for r in rows) for k in fields}))
        all_rows.extend(rows)
    csv_write(OUTPUT / "per-image.csv", all_rows)
    csv_write(OUTPUT / "summary.csv", summaries)


if __name__ == "__main__":
    main()
