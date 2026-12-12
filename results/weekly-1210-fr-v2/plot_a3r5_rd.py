"""Plot complete 48-image Kodak development arms at their physical installed rates."""
import argparse
import csv
from pathlib import Path
from statistics import fmean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


RATES = ("R015", "R055", "R120", "R220")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pairs", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with a.pairs.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    base = [r for r in rows if r["scheme"] == "A3R5_sigma085"]
    curves = [
        ("S0", "baseline", [r for r in base if r["baseline"] == "S0_baseline"], "#4f6583", "o"),
        ("Early content only", "baseline", [r for r in base if r["baseline"] == "Early_content_only"], "#879258", "s"),
        ("A3R5 σ=0.85", "candidate", [r for r in base if r["baseline"] == "S0_baseline"], "#1e7b82", "^"),
        ("A3R5 σ=0.90", "candidate",
         [r for r in rows if r["scheme"] == "A3R5_sigma090" and r["baseline"] == "S0_baseline"], "#a6542d", "D"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.35), constrained_layout=True, sharex=True)
    for axis, (field, title) in zip(axes, (("psnr_db", "RGB PSNR (dB)"), ("ssim", "RGB SSIM"))):
        for label, prefix, data, color, marker in curves:
            if len(data) != 48:
                continue
            by_rate = [[r for r in data if r["tag"] == rate] for rate in RATES]
            if any(len(group) != 12 for group in by_rate):
                raise ValueError(f"Unbalanced rate panel: {label}")
            rate = [fmean(float(r[f"{prefix}_bpp"]) for r in group) for group in by_rate]
            score = [fmean(float(r[f"{prefix}_{field}"]) for r in group) for group in by_rate]
            axis.plot(rate, score, marker=marker, markersize=5, linewidth=1.65, color=color, label=label)
        axis.set(xlabel="Installed bpp", ylabel=title)
        axis.grid(axis="y", linewidth=.6, color="#dce4ed")
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    axes[0].legend(frameon=False, loc="center right", fontsize=8)
    fig.suptitle("Kodak pilot  ·  3 sources × 4 styles per rate", fontsize=11, color="#182939")
    for extension in (".png", ".pdf"):
        fig.savefig(a.out.with_suffix(extension), dpi=210)


if __name__ == "__main__":
    main()
