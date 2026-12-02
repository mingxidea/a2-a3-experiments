"""Show the two VTM settings next to the three Kodak originals at the same display size."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def points(filename, setting):
    with (HERE / filename).open(encoding="utf-8-sig", newline="") as stream:
        return {r["source"]: r for r in csv.DictReader(stream)
                if r["codec"].startswith("vtm_yuv444") and r["setting"] == setting}


def main():
    native = points("scored_native.csv", "qp51")
    scaled = points("measurements_resampled.csv", "s0.50_qp42")
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 7.9), layout="constrained")
    for row, source in enumerate(("kodim03", "kodim13", "kodim23")):
        for col, (record, name) in enumerate(((scaled[source], "Original"), (native[source], "Native QP51"),
                                               (scaled[source], "0.50× QP42"))):
            ax = axes[row, col]
            with Image.open(ROOT / record["image" if col else "reference"]) as image:
                ax.imshow(image)
            title = source + "  |  " + name if col == 0 else f"{name}  ·  {float(record['bpp']):.5f} bpp"
            ax.set_title(title, fontsize=10)
            ax.axis("off")
    fig.savefig(HERE / "vtm_native_vs_half.jpg", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
