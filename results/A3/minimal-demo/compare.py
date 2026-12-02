"""Verify retrieved samples and compose the four-panel comparison in the local project."""
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

demo = Path(__file__).resolve().parent
root = demo.parents[2]
a2 = root / "results/A2"
source = "kodim23"
style = "Pixel"
original = root / "experiments/kodak_style_routes/full24/input/sources" / f"{source}.png"
with (a2 / "rates.csv").open() as stream:
    baseline = next(row for row in csv.DictReader(stream) if row["source"] == source and row["style"] == style)
rates = json.loads((demo / "rates.json").read_bytes())
panels = [("Original", original)]
base_record = json.loads((a2 / "outputs" / source / f"{style}.json").read_bytes())
for bits in (8, 4, 3):
    if bits == 8:
        path = a2 / "outputs" / source / f"{style}.png"
        bpp = float(baseline["installed_bpp"])
    else:
        path = demo / "out" / f"{source}-Q{bits}" / f"{style}.png"
        rate = next(row for row in rates if row["bits"] == bits)
        for suffix, key in (("installed", "installed"), ("first-use", "first_use")):
            n = (demo / f"Q{bits}.{suffix}.bin").stat().st_size
            assert n == rate[key + "_bytes"] and n * 8 / (768 * 512) == rate[key + "_bpp"]
        bpp = rate["installed_bpp"]
    receipt = json.loads(path.with_suffix(".json").read_bytes())
    assert receipt["output_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    for key in ("seed", "cfg", "denoise_steps", "positive_prompt", "layers", "style_sha256",
                "content_gain", "style_gain", "native_cfg", "code_sha256"):
        assert receipt[key] == base_record[key]
    assert receipt["runtime"]["shared_model"] == base_record["runtime"]["shared_model"]
    panels.append((f"Q{bits}   {bpp:.3f} bpp", path))

canvas = Image.new("RGB", (1548, 1124), "#ffffff")
draw = ImageDraw.Draw(canvas)
try:
    font = ImageFont.truetype("arialbd.ttf", 23)
except OSError:
    font = ImageFont.load_default()
for index, (title, path) in enumerate(panels):
    x, y = 12 + (index % 2) * 768, (index // 2) * 558
    draw.text((x, y + 8), title, font=font, fill="#172c35")
    with Image.open(path) as img:
        assert img.size == (768, 512)
        canvas.paste(img.convert("RGB"), (x, y + 41))
canvas.save(demo / "comparison.jpg", quality=94)
