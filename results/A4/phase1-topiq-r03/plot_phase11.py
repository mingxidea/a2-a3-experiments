"""Plot source-group bootstrap intervals for the three-seed Phase 1.1 candidates."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def main():
    root = Path(__file__).resolve().parent
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0), sharey=True)
    comparisons = [("nr", "R01-b8"), ("fr", "R01-b4"), ("fr", "R01-b8")]
    labels = ["NR vs. R01 b8", "FR vs. R01 b4", "FR vs. R01 b8"]
    colors = ["#265f91", "#ab582e", "#ab582e"]
    for axis, metric in zip(axes, ("srcc", "plcc", "rmse")):
        axis.axvline(0, color="#737983", linewidth=.9, linestyle="--")
        for i, (mode, baseline) in enumerate(comparisons):
            data = json.loads((root / f"paired_phase11_{mode}.json").read_bytes())
            candidate, = data["candidates"].values()
            delta = candidate["paired_differences_of_seed_mean"][baseline]["macro"][metric]
            point = delta["point_estimate"]
            lo, hi = delta["interval"]
            axis.errorbar(point, i, xerr=[[point - lo], [hi - point]], fmt="o", color=colors[i],
                          capsize=4, elinewidth=1.8, markersize=5)
        axis.set_title(f"{metric.upper()} ({'lower' if metric == 'rmse' else 'higher'} is better)",
                       fontsize=10, fontweight="bold")
        axis.set_yticks(range(3), labels)
        axis.set_ylim(2.45, -.45)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
        axis.tick_params(axis="both", length=0, labelsize=9)
        axis.grid(axis="x", alpha=.15)
        axis.spines[["left","right","top"]].set_visible(False)
        axis.spines["bottom"].set_color("#aeb3bc")
    fig.suptitle("Phase 1.1 minus R01 on the 429-image development set", x=.52,
                 y=.97, fontsize=13, fontweight="bold")
    fig.text(.52, .05, "Mean across 3 training seeds. Bars show paired 95% intervals from 2,000 resamples of 267 sources.",
             ha="center", fontsize=9)
    fig.subplots_adjust(left=.14, right=.985, top=.70, bottom=.23, wspace=.17)
    fig.savefig(root/"phase11_paired_deltas.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
