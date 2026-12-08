"""Build a two-source gallery from the verified R005 receiver PNGs in this delivery."""
import csv
import hashlib
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parent.parent
STYLES = ("Vector", "Pop_Art", "LEGO", "Line", "Poly", "Origami", "Oil_Painting", "3D_Chibi", "Rick_Morty", "Ghibli")

def font(size, bold=False):
    for name in (("DejaVuSans-Bold.ttf", "arialbd.ttf") if bold else ("DejaVuSans.ttf", "arial.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()

def main():
    with (ROOT / "pilot/phase0_points.csv").open(encoding="utf-8-sig", newline="") as handle:
        metrics = {(r["source"], r["style"]): r for r in csv.DictReader(handle) if r["tag"] == "R005"}
    width, height = 1552, 1096
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((24, 14), "A3R4 at 0.005 bpp  |  Kodak receiver images", font=font(36, True), fill="#172330")
    draw.text((25, 65), "Ten installed target styles per source. Labels show measured rates per original pixel.", font=font(20), fill="#34495b")
    for group, src in enumerate(("kodim03", "kodim23")):
        top = 111 + group * 490
        group_rows = [metrics[src, s] for s in STYLES]
        b = {int(r["installed_bytes"]) for r in group_rows}
        if len(b) != 1:
            raise ValueError(f"Styles have unequal wire sizes: {src}")
        installed = b.pop()
        cold = [float(r["first_use_bpp"]) for r in group_rows]
        draw.text((24, top), f"{src}    {installed} B  /  {float(group_rows[0]['installed_bpp']):.6f} installed bpp"
                  f"     |     first use with style: {min(cold):.5f} to {max(cold):.5f} bpp",
                  font=font(22, True), fill="#173c56")
        for idx, style in enumerate(STYLES):
            row = metrics[src, style]
            path = ROOT / "a3-ultralow-images" / f"{src}-R005" / (style + ".png")
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["image_sha256"]:
                raise ValueError(path)
            x = 24 + idx % 5 * 304
            y = top + 42 + idx // 5 * 215
            with Image.open(path) as image:
                thumb = ImageOps.contain(image.convert("RGB"), (284, 183), Image.Resampling.LANCZOS)
            sheet.paste(thumb, (x + (284 - thumb.width) // 2, y))
            draw.text((x + 142, y + 187), style.replace("_", " "), anchor="mt", font=font(17), fill="#253340")
    sheet.save(ROOT / "fig_r005_ten_styles.jpg", quality=91, optimize=True, subsampling=0)

if __name__ == "__main__":
    main()


