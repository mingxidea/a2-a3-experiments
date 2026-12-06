"""Report style-specific effects of the 0.05 reference loss from six archived paired runs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from compare_ref_penalty import (HERE, LEGACY, RATINGS_FILE, SEEDS, STYLES, identify, load_data,
                                 read_tiers)
from compare_runs import load_run, resample, sha


def group_weights(groups, draws=2000):
    names, inverse = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(20261120)
    count = np.zeros((draws, len(names)), dtype=np.int32)
    for i in range(draws):
        sample = rng.integers(len(names), size=len(names))
        count[i] = np.bincount(sample, minlength=len(names))
    image_counts = count[:, inverse]
    return image_counts / image_counts.sum(axis=1, keepdims=True)


def plot_effects(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    figure, axes = plt.subplots(1, 2, figsize=(10.3, 5.9), sharey=True)
    measures = [("matched_gt_mismatched", 100, -.12, "#25618c", "Correct vs. wrong source"),
                ("matched_gt_degraded", 100, .12, "#b36c32", "Correct vs. degraded")]
    style_order = [row["profile"].replace("_"," ") for row in rows]
    for ax, metrics in zip(axes, (measures, [("srcc", 1, 0., "#216e63", "Pure style")])):
        for metric, scale, offset, color, label in metrics:
            center, low, high = (scale * np.array([r[metric+s] for r in rows])
                                 for s in ("_delta", "_delta_ci95_lo", "_delta_ci95_hi"))
            ax.errorbar(center, np.arange(len(rows)) + offset, xerr=[center-low, high-center],
                        fmt="o", color=color, markersize=4, capsize=2.5, linewidth=1.4, label=label)
        ax.axvline(0, color="#555555", linestyle="--", linewidth=.8)
        ax.set_yticks(range(len(rows)), style_order)
        ax.set_ylim(len(rows)-.55, -.65)
        ax.grid(axis="x", alpha=.16)
        ax.spines[["left","right","top"]].set_visible(False)
        ax.spines["bottom"].set_color("#989da2")
        ax.tick_params(axis="both", length=0, labelsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    axes[0].set_title("Reference win rate", loc="left", fontsize=12, weight="bold")
    axes[0].set_xlabel("Difference in percentage points")
    axes[1].set_title("Pure-style ranking", loc="left", fontsize=12, weight="bold")
    axes[1].set_xlabel("Difference in Spearman correlation")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.125,.92),
                  ncol=2, frameon=False, fontsize=9, handlelength=1.4)
    figure.suptitle("Effect of training FR with a reference-ranking loss", x=.14, y=.965,
                    ha="left", fontsize=16, weight="bold")
    figure.text(.14,.035,"Loss weight 0.05 minus matched-only. Mean of 3 seeds with pointwise 95% intervals from 267 source groups.",
                fontsize=9, color="#41474e")
    figure.subplots_adjust(left=.14,right=.97,top=.80,bottom=.15,wspace=.20)
    figure.savefig(path,dpi=160,facecolor="white")
    plt.close(figure)


def main(stage, plot=False):
    ids, groups, labels, manifest, _, archive, _, _ = load_data(
        stage / "train_dev.json", LEGACY / "data" / RATINGS_FILE)
    published = json.loads((stage / "paired_ref_penalty.json").read_bytes())
    if published["status"] != "complete_three_seed_comparison":
        raise ValueError("A verified full reference comparison is required")
    pairs = identify([stage / "runs"], None, SEEDS)
    point, indicators, preds = [], [], []
    for seed in SEEDS:
        for i, root in enumerate(pairs[seed]):
            arm = "penalty" if i else "control"
            receipt = published["input_runs"][f"{arm}-{seed}"]
            run = load_run(root, "fr", ids, labels, manifest)
            tiers, _, digest = read_tiers(root / "dev_reference_tiers.csv", ids, archive)
            if (digest != receipt["three_tier_predictions_sha256"] or
                    run.info["predictions_sha256"] != receipt["predictions_sha256"] or
                    sha((root / "dev_report.json").read_bytes()) != receipt["report_sha256"]):
                raise ValueError(f"Predictions changed at {root}")
            wins = np.stack([tiers[0] > tiers[t] for t in (1, 2)], axis=-1)
            style_corr = np.array([run.absolute["per_style"][s]["srcc"] for s in STYLES])
            point.append(np.column_stack([style_corr, wins.mean(axis=0)]))
            preds.append(run.predictions)
            indicators.append(wins)
    values = np.asarray(point)
    avg = [values[i::2].mean(axis=0) for i in (0,1)]
    delta = avg[1] - avg[0]
    ranking, _ = resample(labels, labels, preds, groups, samples=2000, seed=20261120)
    rank_delta = (ranking[1::2, :, 0] - ranking[::2, :, 0]).mean(axis=0)
    wins = np.asarray(indicators, dtype=np.float64)
    mean_change = (wins[1::2] - wins[::2]).mean(axis=0)
    ref_delta = (group_weights(groups) @ mean_change.reshape(len(ids), -1)).reshape(2000, len(STYLES), 2)
    draws = np.concatenate((rank_delta[:, :, None], ref_delta), axis=2)
    metrics = ("srcc", "matched_gt_mismatched", "matched_gt_degraded")
    macro = published["paired_contrasts"]["penalty_minus_control"]["metrics"]
    for i, name in enumerate(metrics):
        if (not np.isclose(delta[:, i].mean(), macro[name]["estimate"], atol=1e-8, rtol=0) or
                not np.allclose(np.quantile(draws[:, :, i].mean(axis=1), [.025, .975]),
                                macro[name]["source_ci95"], atol=1e-8, rtol=0)):
            raise ValueError(f"Per-profile results do not recover the paired macro results for {name}")
    rows = []
    for i, style in enumerate(STYLES):
        row = {"profile":style, "images":len(ids), "source_groups":len(set(groups)), "training_seeds":len(SEEDS)}
        for j, name in enumerate(metrics):
            lo, hi = np.quantile(draws[:, i, j], [.025, .975])
            row.update({name+"_control":avg[0][i, j], name+"_ref05":avg[1][i, j],
                        name+"_delta":delta[i, j], name+"_delta_ci95_lo":lo, name+"_delta_ci95_hi":hi})
        rows.append(row)
    with (stage / "fr_reference_by_style.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if plot:
        plot_effects(rows, stage / "fr_reference_tradeoff.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=HERE)
    parser.add_argument("--plot", action="store_true")
    options = parser.parse_args()
    main(options.stage, options.plot)
