"""Draw a Kodak source and eight real receiver outputs at their measured rates."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("generated", "historical", "inventory", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--source", default="kodim03")
    parser.add_argument("--style", default="Vector")
    args = parser.parse_args()
    recent = json.loads((args.generated / "render/prepared.json").read_bytes())
    old = json.loads(args.inventory.read_bytes())
    assets = Path("results/A3/kodak24-new10/assets")
    panels = []
    source = args.generated / "reference" / (args.source + ".png")
    source_sha = sha(source)
    for archived, rows in ((False, recent), (True, old)):
        root, prefix = (args.historical, assets) if archived else (args.generated, Path("."))
        for row in rows:
            if row["source"] != args.source or row["style"] != args.style:
                continue
            if row["reference_sha256"] != source_sha:
                raise ValueError("Reference digest differs across rates")
            image, receipt, stream = (root / Path(row[field]).relative_to(prefix)
                                      for field in ("image", "receipt", "stream"))
            metadata = json.loads(receipt.read_bytes())
            digest = sha(image)
            if (sha(stream) != row["stream_sha256"] or stream.stat().st_size != row["installed_bytes"]
                    or metadata["source_id"] != row["key"] or metadata["style_id"] != args.style
                    or metadata["output_sha256"] != digest or metadata["style_sha256"] != row["style_sha256"]):
                raise ValueError(f"Receiver record disagrees for {image}")
            if archived and (row["image_sha256"] != digest or row["receipt_sha256"] != sha(receipt)):
                raise ValueError(f"Historical output differs: {image}")
            bpp = stream.stat().st_size * 8 / row["source_pixels"]
            panels.append((bpp, row["tag"], image, stream.stat().st_size))
    if len(panels) != 8 or len({x[1] for x in panels}) != 8:
        raise ValueError("Eight distinct operating points are required")
    panels.sort()
    display = [("Source", "", source)]
    display.extend((f"{bpp:.5f} bpp", f"{size:,} B", path) for bpp, _, path, size in panels)
    title_font, label_font, size_font = (ImageFont.truetype("DejaVuSans.ttf", n) for n in (29, 22, 18))
    width, gutter, margin, top = 465, 18, 22, 66
    with Image.open(source) as im:
        original_size = im.size
        height = round(width * im.height / im.width)
    stride = height + 48
    chart = Image.new("RGB", (2 * margin + 3 * width + 2 * gutter, top + 3 * stride + 5), "white")
    draw = ImageDraw.Draw(chart)
    draw.text((margin, 16), f"Kodak24  /  {args.source}  /  {args.style}", font=title_font, fill="#191d21")
    for i, (label, size, path) in enumerate(display):
        x = margin + i % 3 * (width + gutter)
        y = top + i // 3 * stride
        with Image.open(path) as im:
            if im.size != original_size:
                raise ValueError(f"Unexpected dimensions for {path}")
            chart.paste(im.convert("RGB").resize((width, height), Image.Resampling.LANCZOS), (x, y))
        draw.text((x, y + height + 5), label, font=label_font, fill="#191d21")
        draw.text((x + width, y + height + 9), size, anchor="ra", font=size_font, fill="#454b50")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    chart.save(args.output, format="PNG")


if __name__ == "__main__":
    main()
