"""Plot measured Kodak24 rates and adjacent paired differences."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator


PANELS = (
    ("dinov2", "DINOv2 content similarity", "#22635d"),
    ("fr_content_prediction", "FR content score", "#22635d"),
    ("nr_target_style_score", "NR target-style preference", "#704991"),
    ("fr_target_style_score", "FR target-style preference", "#704991"),
)
HISTORICAL = {"R020", "R055", "R120", "R160"}


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rate_gains", type=Path, help="Output of rate_gains.py")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = sorted(read_table(args.rate_gains / "rate_points.csv"), key=lambda row: float(row["installed_bpp"]))
    intervals = read_table(args.rate_gains / "adjacent_intervals.csv")
    if len(rows) != 8 or len({row["tag"] for row in rows}) != 8:
        raise ValueError("Expected eight distinct measured rate points")
    rates = [float(row["installed_bpp"]) for row in rows]
    tick_labels = [format(rate, ".3f").lstrip("0") for rate in rates]
    fig, axes = plt.subplots(4, 2, figsize=(11, 9.3), layout="constrained",
                             gridspec_kw={"width_ratios": (1.4, 1)})
    for (metric, label, color), (curve, changes) in zip(PANELS, axes):
        scores = [float(row[metric]) for row in rows]
        curve.set_xscale("log")
        curve.plot(rates, scores, color=color, lw=1.5)
        for row, rate, score in zip(rows, rates, scores):
            face = "white" if row["tag"] in HISTORICAL else color
            curve.plot(rate, score, "o", ms=6.2, markerfacecolor=face, markeredgecolor=color, markeredgewidth=1.4)
        curve.set_ylabel(label)
        curve.set_xticks(rates, tick_labels)
        curve.xaxis.set_minor_locator(NullLocator())
        curve.grid(axis="y", alpha=.2)
        points = {(row["from_tag"], row["to_tag"]): row for row in intervals if row["metric"] == metric}
        changes.axhline(0, color=".5", lw=.9)
        changes.set_xticks(range(7), tick_labels[1:])
        for index, (begin, end) in enumerate(zip(rows, rows[1:])):
            row = points[begin["tag"], end["tag"]]
            changes.vlines(index, float(row["ci_low"]), float(row["ci_high"]), color=color, lw=1.5)
            changes.plot(index, float(row["delta"]), "o", color=color, ms=4)
        changes.grid(axis="y", alpha=.2)
        for axis in (curve, changes):
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(axis="both", labelsize=8)
    axes[0, 0].set_title("Mean across 24 images and 10 styles", loc="left", fontsize=12)
    axes[0, 1].set_title("Gain over preceding rate, paired 95% CI", loc="left", fontsize=12)
    axes[-1, 0].set_xlabel("Measured pre-installed bits per original pixel (log scale)")
    axes[-1, 1].set_xlabel("Higher of the two measured rates (bpp)")
    keys = [Line2D([], [], linestyle="none", marker="o", color=".25",
                   markerfacecolor=face, label=name) for face, name in
            [("white", "Original rate"), (".25", "Added rate")]]
    axes[0, 0].legend(handles=keys, loc="best", fontsize=8, frameon=False)
    fig.suptitle("Kodak24  |  A3R3 style transmission", fontsize=16)
    fig.savefig(args.output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
