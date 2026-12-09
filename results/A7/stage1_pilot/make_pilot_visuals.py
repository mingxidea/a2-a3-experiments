"""Build the two Stage 1 contact sheets from the frozen, hash-bound pilot scores."""
import argparse
import csv
import hashlib
import io
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image, ImageDraw, ImageFont, ImageOps

STYLES = ("Oil_Painting", "Vector", "Origami", "Rick_Morty")
RATES = ("R015", "R220")
COLUMNS = (
    ("S0_baseline", "S0 baseline"), ("S1_early_content_ramp", "S1"),
    ("S2_early_neutral_prompt", "S2"), ("S3_heavy_early_anchor", "S3"),
    ("S4_front_loaded_sigmas", "S4"), ("S4b_dense_early_sigmas", "S4b"),
)
FIELDS = ("psnr_db", "dino_mix", "nr_r03_target_style_score")
SOURCES = ("kodim03", "kodim23")
INK, MUTED, TEAL = "#172a31", "#455c64", "#08796c"


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(name, size)


def read_image(path, expected):
    blob = Path(path).read_bytes()
    if hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError(f"Image checksum mismatch: {path}")
    with Image.open(io.BytesIO(blob)) as im:
        return im.convert("RGB")


def publish(path, canvas):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        canvas.save(tmp, format="JPEG", quality=90, optimize=True, subsampling=0)
        if tmp.stat().st_size >= 3_000_000:
            raise ValueError(f"JPEG exceeds the 3 MB review limit: {path}")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def sheet(source, index, out):
    pad, sidebar, gap, width, height, footer = 26, 136, 8, 288, 192, 32
    start = pad + sidebar
    top = 108
    step = height + footer + 8
    canvas = Image.new("RGB", (start + 7 * (width + gap) - gap + pad, top + 8 * step + pad), "#fafbfa")
    draw = ImageDraw.Draw(canvas)
    title, heading, small, metric = font(29, True), font(18, True), font(15), font(14)
    draw.text((pad, 16), f"Kodak24  /  {source}", fill=INK, font=title)
    draw.text((pad, 55), "Stage 1 pilot   |   Endpoint rate comparison", fill=MUTED, font=small)
    for col, label in enumerate(["Source", *(s for _, s in COLUMNS)]):
        x = start + col * (width + gap)
        draw.text((x + width / 2, top - 22), label, anchor="mm", fill=INK, font=heading)
    reference = None
    ref_hash = None
    for row_num, (style, rate) in enumerate((st, rt) for st in STYLES for rt in RATES):
        y = top + row_num * step
        if row_num % 2 == 0:
            draw.line((pad, y - 5, canvas.width - pad, y - 5), fill="#80949a", width=2)
        draw.text((pad, y + 72), style.replace("_", " "), font=heading, fill=INK)
        draw.text((pad, y + 101), rate, font=heading, fill=TEAL)
        for col, (scheme, _) in enumerate(COLUMNS, 1):
            row = index[source, style, rate, scheme]
            if reference is None:
                ref_hash = row["reference_sha256"]
                reference = read_image(row["reference"], ref_hash)
            if row["reference_sha256"] != ref_hash:
                raise ValueError(f"Conflicting reference at {source}/{style}/{rate}/{scheme}")
            image = read_image(row["image"], row["image_sha256"])
            if image.size != reference.size:
                raise ValueError(f"Source/receiver dimensions differ: {row['image']}")
            if col == 1:
                canvas.paste(ImageOps.pad(reference, (width,height), method=Image.Resampling.LANCZOS,
                                          color="#e1e6e5"), (start,y))
            x = start + col * (width + gap)
            canvas.paste(ImageOps.pad(image,(width,height),method=Image.Resampling.LANCZOS,
                                      color="#e1e6e5"), (x,y))
            values = tuple(float(row[k]) for k in FIELDS)
            if not all(map(math.isfinite,values)):
                raise ValueError(f"Nonfinite score at {row['id']}")
            label = f"PSNR {values[0]:.2f}  DINO_mix {values[1]:.3f}  R03 {values[2]:.3f}"
            if draw.textlength(label,font=metric) > width:
                raise ValueError(f"Metric label exceeds cell width: {label}")
            draw.text((x + width / 2,y + height + footer / 2),label,anchor="mm",font=metric,fill=INK)
    publish(out / f"visual_check_{source}.jpg",canvas)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores",type=Path,default=Path(__file__).with_name("pilot_all_metrics.csv"))
    p.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    args = p.parse_args()
    with args.scores.open(encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f))
    index = {(r["source"],r["style"],r["tag"],r["scheme"]):r for r in rows}
    if len(index)!=360 or len(rows)!=len(index):
        raise ValueError("Expected 360 uniquely scored pilot cells")
    for source in SOURCES:
        sheet(source,index,args.out)


if __name__ == "__main__":
    main()
