"""Build the content-transmission plot and the exact-hash visual comparison."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


ORDER = ("indep", "mismatch", "R_text", "R015", "R055", "R120", "R220")
LABELS = ("Style only", "Mismatch", "Text only", "R015", "R055", "R120", "R220")
STYLES = ("Oil_Painting", "Vector", "Origami", "Rick_Morty")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def figures(summary, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = {(row["tier"], row["metric"]): row for row in read(summary)
            if row["scope"] == "Kodak24"}
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    for ax, (field, title) in zip(axes.flat, (
        ("psnr_db", "RGB PSNR (dB)"), ("ssim", "RGB SSIM"), ("dino_mix", "DINO spatial"),
        ("lpips_cpu", "LPIPS (lower is better)"), ("csd_top1", "CSD Top-1"),
        ("nr_r03_target_style_score", "Style-TOPIQ-NR R03"),
    )):
        ax.set_title(title)
        for i, tier in enumerate(ORDER):
            row = rows.get((tier, field))
            if row is None:
                continue
            mean, lo, hi = (float(row[key]) for key in ("mean", "ci_low", "ci_high"))
            ax.errorbar(i, mean, [[mean - lo], [hi - mean]], fmt="o", capsize=4,
                        color=("#976295" if i < 2 else "#265a81"))
        ax.set_xticks(range(len(ORDER)), LABELS, rotation=27, ha="right")
        ax.grid(axis="y", alpha=.25)
    fig.suptitle("Kodak24 content transmission · source-cluster bootstrap 95% intervals")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_task4_content_transmission_ladder.{ext}", dpi=180)
    plt.close(fig)


def visual(args):
    archived = {(row["source"], row["style"], row["tag"]): row for row in read(args.stage0_csv)}
    references = args.references
    out = args.out
    headers = ("Source", "Control4A-indep", "R_text", "R055", "R220")
    cell_w, cell_h, margin, label_w = 278, 190, 12, 105
    sheet = Image.new("RGB", (label_w + 5*cell_w + 2*margin, 37 + 8*cell_h + margin), "#fafafa")
    draw = ImageDraw.Draw(sheet)

    def paste(path, expected, x, y):
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Image checksum mismatch: {path}")
        with Image.open(path) as image:
            tile = ImageOps.contain(image.convert("RGB"), (cell_w - 8, cell_h - 8),
                                    Image.Resampling.LANCZOS)
        sheet.paste(tile, (x + (cell_w - tile.width)//2, y + (cell_h - tile.height)//2))

    for j, label in enumerate(headers):
        draw.text((margin + label_w + j*cell_w + 8, margin), label, fill="#171717")
    for i, (source, style) in enumerate((source, style) for source in ("kodim03", "kodim23")
                                        for style in STYLES):
        y = 35 + i*cell_h
        draw.multiline_text((margin, y + cell_h//2 - 8), f"{source}\n{style.replace('_', ' ')}",
                            fill="#171717")
        reference = references / f"{source}.png"
        x = margin + label_w
        paste(reference, archived[source, style, "R_text"]["reference_sha256"], x, y)
        img = args.indep / source / f"{style}.png"
        import json
        receipt = json.loads(img.with_suffix(".json").read_bytes())
        if receipt.get("source") != source or receipt.get("style") != style:
            raise ValueError("Independent image receipt identity mismatch")
        paste(img, receipt["output_sha256"], x + cell_w, y)
        for j, (tag, root) in enumerate(zip(("R_text", "R055", "R220"), (args.text, args.r055, args.r220)), 2):
            path = root / f"{source}-{tag}" / f"{style}.png"
            paste(path, archived[source, style, tag]["image_sha256"], x + j*cell_w, y)
    sheet.save(out / "fig_task4_visual_examples.jpg", quality=90, optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    plot = modes.add_parser("plot")
    plot.add_argument("--summary", type=Path, required=True)
    comparison = modes.add_parser("visual")
    for flag in ("stage0-csv", "references", "indep", "text", "r055", "r220"):
        comparison.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "plot":
        figures(args.summary, args.out)
    else:
        visual(args)


if __name__ == "__main__":
    main()
