"""Render stand-alone JPEG comparisons from completed Kodak route outputs."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

BASE = Path(__file__).resolve().parent
ROUTES = ("route1", "route3", "route4")
FEATURED = (("kodim03", "LEGO"), ("kodim13", "Line"), ("kodim23", "Van_Gogh"))
COLUMNS = ("Kodak source", "COCO style reference", "Route 1", "Route 3", "Route 4")
CELL_W, CELL_H, LABEL_W, PAD = 370, 265, 178, 18


def font(size):
    return ImageFont.load_default(size=size)


def paint_row(canvas, draw, y, source, style, image_paths):
    draw.text((PAD, y + 50), source, font=font(21), fill="#adc1cf")
    draw.text((PAD, y + 80), style.replace("_", " "), font=font(22), fill="#f5f8fa")
    for col, path in enumerate(image_paths):
        x = LABEL_W + col * CELL_W
        width, height = CELL_W - PAD, CELL_H - PAD
        draw.rectangle((x, y, x + width, y + height), fill="#202d36")
        with Image.open(path) as opened:
            display = ImageOps.contain(opened.convert("RGB"), (width, height), Image.Resampling.LANCZOS)
        canvas.paste(display, (x + (width - display.width) // 2, y + (height - display.height) // 2))


def render(target, title, cases, assets):
    header = 132
    width = LABEL_W + CELL_W * len(COLUMNS)
    canvas = Image.new("RGB", (width, header + CELL_H * len(cases) + PAD), "#111b24")
    draw = ImageDraw.Draw(canvas)
    draw.text((PAD, 17), title, fill="#f5f8fa", font=font(35))
    draw.text((PAD, 65), "COCO reference shows a different scene. Image proportions are preserved.",
              fill="#adc1cf", font=font(19))
    for col, label in enumerate(COLUMNS):
        draw.text((LABEL_W + col * CELL_W, 103), label, fill="#f5f8fa", font=font(23))
    for row, (source, style) in enumerate(cases):
        paint_row(canvas, draw, header + row * CELL_H, source, style, assets[source, style])
    canvas.save(target, "JPEG", quality=95, subsampling=0, optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=BASE / "input")
    parser.add_argument("--out", type=Path, default=BASE / "out")
    parser.add_argument("--report", type=Path, default=BASE / "report")
    args = parser.parse_args()
    manifest = json.loads((args.input / "manifest.json").read_bytes())
    assets = {}
    missing = []
    for source in manifest["sources"]:
        for style in manifest["styles"]:
            key = source["id"], style["id"]
            outputs = tuple(args.out / route / key[0] / f"{key[1]}.png" for route in ROUTES)
            missing.extend(path for path in outputs if not path.is_file())
            assets[key] = (args.input / source["path"], args.input / style["refs"][0]["path"], *outputs)
    if missing:
        print(f"Awaiting {len(missing)} route images. First missing: {missing[0]}", flush=True)
        return
    root = args.report / "contact-sheets"
    root.mkdir(parents=True, exist_ok=True)
    render(root / "featured.jpg", "Kodak routes / Three scenes", FEATURED, assets)
    style_ids = [style["id"] for style in manifest["styles"]]
    for source in manifest["sources"]:
        stem = source["id"]
        for page, offset in enumerate(range(0, len(style_ids), 11), start=1):
            cases = [(stem, style) for style in style_ids[offset:offset + 11]]
            render(root / f"{stem}-{page}.jpg", f"{stem} / Styles {offset + 1} to {offset + len(cases)}",
                   cases, assets)
    print(f"Contact sheets written to {root}", flush=True)


if __name__ == "__main__":
    main()
