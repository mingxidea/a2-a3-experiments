"""Plot the held-out twelve-rate Kodak receiver confirmation panel."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FixedLocator, NullLocator, PercentFormatter
import numpy as np

WORK = Path(__file__).resolve().parent
DEFAULT_OUT = WORK.parents[1] / "results/weekly-1210-fr/confirmation"
ROUTES = (
    ("S0", "S0", "#596170", "o", "--"),
    ("Early", "Early content", "#166e83", "^", "-"),
    ("R03_fallback", "R03 fallback", "#a34f35", "s", "-"),
)
SOURCES = {"kodim04", "kodim09", "kodim18"}
STYLES = {"Oil_Painting", "Vector", "Origami", "Rick_Morty"}
TAGS = ("R_text", "R005", "R0075", "R010", "R015", "R020", "R035", "R055",
        "R080", "R120", "R160", "R220")


def load_panel(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    indexed = {(row["source"], row["style"], row["tag"]): row for row in rows}
    expected = set(product(SOURCES, STYLES, TAGS))
    if len(rows) != len(indexed) or set(indexed) != expected:
        raise ValueError(f"Expected 144 unique matched observations; missing {sorted(expected - set(indexed))}")
    cases = sorted(product(SOURCES, STYLES))
    panel = [[indexed[source, style, tag] for source, style in cases] for tag in TAGS]
    rates = np.array([[float(row["installed_bpp"]) for row in group] for group in panel])
    if not np.isfinite(rates).all() or not (rates > 0).all() or not (np.diff(rates, axis=0) > 0).all():
        raise ValueError("Installation bpp must be finite, positive and increasing in every case")
    metrics = {}
    for prefix, *_ in ROUTES:
        psnr = np.array([[float(row[f"{prefix}_psnr_db"]) for row in group] for group in panel])
        csd = np.array([[float(row[f"{prefix}_csd_top1"]) for row in group] for group in panel])
        if not np.isfinite(psnr).all() or not np.isin(csd, (0, 1)).all():
            raise ValueError(f"Invalid PSNR or binary CSD for {prefix}")
        metrics[prefix] = (psnr.mean(axis=1), csd.mean(axis=1), (np.diff(psnr, axis=0) > 0).sum(axis=1))
    return rates.mean(axis=1), metrics


def figure(rates, metrics):
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8, "pdf.fonttype": 42, "svg.fonttype": "none", "axes.titlesize": 9.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .65, "xtick.major.size": 3, "ytick.major.size": 3,
    })
    fig = plt.figure(figsize=(7.15, 6.45))
    grid = fig.add_gridspec(3, 1, left=.15, right=.96, top=.86, bottom=.155,
                           height_ratios=(1.45, 1.05, .72), hspace=.63)
    rd = fig.add_subplot(grid[0])
    csd = fig.add_subplot(grid[1], sharex=rd)
    wins = fig.add_subplot(grid[2])
    for axis in (rd, csd):
        axis.set_xscale("log")
        axis.set_xlim(rates[0] * .87, rates[-1] * 1.12)
        axis.grid(axis="y", color="#e4e7ea", lw=.7)
        axis.set_axisbelow(True)
        axis.xaxis.set_minor_locator(NullLocator())
    for prefix, label, color, marker, linestyle in ROUTES:
        values, quality, _ = metrics[prefix]
        gain = values[-1] - values[TAGS.index("R015")]
        common = dict(color=color, marker=marker, markersize=3.7, linewidth=1.35, linestyle=linestyle)
        rd.plot(rates, values, label=f"{label}  ({gain:+.2f} dB)", **common)
        csd.plot(rates, quality, **common)
    rd.set_ylabel("Mean PSNR (dB)")
    rd.tick_params(axis="x", labelbottom=False, bottom=False)
    csd.set_ylabel("CSD Top-1")
    csd.set_xlabel("Mean installed bitrate (bpp, log scale)")
    csd.set_ylim(-.04, 1.04)
    csd.yaxis.set_major_locator(FixedLocator((0, .25, .5, .75, 1)))
    csd.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ticks = (.0025, .005, .01, .02, .05, .1, .22)
    csd.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
    fig.legend(*rd.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.14, .945),
               ncols=3, frameon=False, borderaxespad=0, columnspacing=1.7)

    counts = np.array([metrics[prefix][2] for prefix, *_ in ROUTES])
    colors = LinearSegmentedColormap.from_list("wins", ("#f5f7f9", "#8cabba", "#244c60"))
    wins.imshow(counts, vmin=0, vmax=12, cmap=colors, aspect="auto", interpolation="nearest",
                extent=(-.5, 10.5, 2.5, -.5))
    wins.set_xlim(-.5, 11.65)
    wins.set_yticks(range(3), [label for _, label, *_ in ROUTES])
    wins.tick_params(axis="both", length=0)
    wins.spines[["bottom", "left"]].set_visible(False)
    destinations = [tag.removeprefix("R") for tag in TAGS[1:]]
    wins.set_xticks([*range(11), 11.12], [*destinations, "Total"])
    wins.set_xlabel("Higher-rate tag in each adjacent pair")
    for row, values in enumerate(counts):
        for col, value in enumerate(values):
            wins.text(col, row, str(value), ha="center", va="center", fontsize=7.2,
                      color="white" if value >= 8 else "#172332")
        wins.text(11.12, row, f"{values.sum()}/132", ha="center", va="center", fontsize=7.2, weight="bold")
    for axis, label, title in (
        (rd, "a", "Rate–distortion"),
        (csd, "b", "Target style recognition"),
        (wins, "c", "Strict PSNR increases per adjacent pair (out of 12)"),
    ):
        axis.set_title(title, loc="left", pad=5)
        axis.text(-.14, 1.03, label, transform=axis.transAxes, fontsize=10.5, weight="bold")
    fig.text(.15, .955, "Legend values show R015 to R220 PSNR gain", fontsize=7.3, color="#4d5660")
    fig.text(.15, .046, "Held-out Kodak pilot. Three independent sources, four styles and twelve rates.\n"
                        "Style and bitrate observations are paired repeats within each source.",
             fontsize=7.1, linespacing=1.45)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=DEFAULT_OUT / "twelve-rate/paired_selection.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--alignment", type=Path, default=WORK / "run-records/rd-12rate.alignment.json")
    args = parser.parse_args()
    sys.path.insert(0, str(Path.home() / ".codex/skills/nature-figure/scripts"))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    fig = figure(*load_panel(args.panel))
    args.alignment.parent.mkdir(parents=True, exist_ok=True)
    alignment = require_matplotlib_panel_alignment(fig, strict=True)
    args.alignment.write_text(json.dumps(alignment, indent=2), encoding="utf-8")
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "rd-12rate.pdf")
    fig.savefig(args.out / "rd-12rate.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
