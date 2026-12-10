import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
OMNI = ROOT / "results/weekly-1210-style-correlations/omni-ratings-input.csv"
KODAK = ROOT / "results/weekly-1210-style-correlations/kodak-r03-input.csv"
STYLES = ["Vector", "Pop_Art", "LEGO", "Line", "Poly", "Origami",
          "Oil_Painting", "3D_Chibi", "Rick_Morty", "Ghibli"]
PAIRS = list(combinations(range(len(STYLES)), 2))
PAIR_INDEX = tuple(zip(*PAIRS))
REPS = 3000
SEED = 1210


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def correlations(x):
    return np.stack([np.corrcoef(rankdata(x, method="average", axis=0), rowvar=False),
                     np.corrcoef(x, rowvar=False)])


def analyze(name, rows, prefix, group_key):
    x = np.array([[float(row[prefix + style]) for style in STYLES] for row in rows])
    assert np.isfinite(x).all()
    assert np.all(x.std(axis=0) > 0)
    groups = {}
    for index, row in enumerate(rows):
        assert row[group_key]
        groups.setdefault(row[group_key], []).append(index)
    groups = list(groups.values())
    point = correlations(x)
    resampled = np.empty((REPS, 2, len(PAIRS)))
    rng = np.random.default_rng(SEED)
    for repeat in range(REPS):
        indices = rng.integers(len(groups), size=len(groups))
        sampled = x[np.concatenate([groups[i] for i in indices])]
        sample = correlations(sampled)
        resampled[repeat] = sample[:, PAIR_INDEX[0], PAIR_INDEX[1]]
    assert np.isfinite(resampled).all()
    bounds = np.quantile(resampled, [.025, .975], axis=0)
    metadata = {"images": len(x), "groups": len(groups),
                "min_group_size": min(map(len, groups)), "max_group_size": max(map(len, groups))}
    for i, kind in enumerate(("spearman", "pearson")):
        matrix = point[i]
        assert np.allclose(matrix.T, matrix) and np.allclose(matrix.diagonal(), 1)
        with (OUT / f"{name}-{kind}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["style", *STYLES])
            writer.writerows([style, *[f"{v:.8f}" for v in row]] for style, row in zip(STYLES, matrix))
        point_pairs = matrix[PAIR_INDEX]
        with (OUT / f"{name}-{kind}-pairs.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["style_1", "style_2", "correlation", "ci95_low", "ci95_high"])
            for j in np.argsort(point_pairs):
                a, b = PAIRS[j]
                writer.writerow([STYLES[a], STYLES[b], f"{point_pairs[j]:.8f}",
                                 f"{bounds[0,i,j]:.8f}", f"{bounds[1,i,j]:.8f}"])
        metadata[kind] = {
            "min": float(point_pairs.min()), "median": float(np.median(point_pairs)),
            "mean": float(point_pairs.mean()), "max": float(point_pairs.max()),
            "negative": int((point_pairs < 0).sum()),
            "ci_entirely_negative": int((bounds[1, i] < 0).sum()),
            "ci_entirely_positive": int((bounds[0, i] > 0).sum()),
        }
    return point, metadata


def within_strata(name, rows, prefix, strata_keys):
    strata = {}
    for row in rows:
        key = tuple(row[column] for column in strata_keys)
        strata.setdefault(key, []).append([float(row[prefix + style]) for style in STYLES])
    blocks = [np.asarray(values) for values in strata.values()]
    centered = [{
        "spearman": (rankdata(x, method="average", axis=0) - (len(x) + 1) / 2) / len(x),
        "pearson": x - x.mean(axis=0),
    } for x in blocks]
    results = {}
    for kind in ("spearman", "pearson"):
        x = np.concatenate([block[kind] for block in centered])
        assert np.isfinite(x).all() and np.all(x.std(axis=0) > 0)
        matrix = np.corrcoef(x, rowvar=False)
        with (OUT / f"{name}-within-strata-{kind}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["style", *STYLES])
            writer.writerows([style, *[f"{v:.8f}" for v in row]] for style, row in zip(STYLES, matrix))
        pairs = matrix[PAIR_INDEX]
        results[kind] = {
            "minimum": float(pairs.min()), "median": float(np.median(pairs)),
            "maximum": float(pairs.max()), "negative_pairs": int((pairs < 0).sum()),
        }
    return {
        "strata": len(strata),
        "strata_columns": strata_keys,
        "constant_columns_by_style": {
            style: int(sum(np.ptp(x[:, i]) == 0 for x in blocks))
            for i, style in enumerate(STYLES)
        },
        **results,
    }

def heatmaps(points):
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(12.8, 8.8), constrained_layout=True)
    grid = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, .045])
    titles = ["OmniConsistency\nVLM personas · all images",
              "OmniConsistency\nVLM personas · New10 images",
              "Kodak24 received images\nStyle-TOPIQ-NR R03 heads"]
    distance = np.clip(1 - points[0][0][0], 0, 2)
    np.fill_diagonal(distance, 0)
    tree = linkage(squareform(distance, checks=False), method="average", optimal_ordering=True)
    order = dendrogram(tree, no_plot=True)["leaves"]
    labels = [STYLES[i].replace("_", " ") for i in order]
    axes = []
    for i, (kind, symbol) in enumerate([("Spearman", "ρ"), ("Pearson", "r")]):
        for j, ((point, meta), title) in enumerate(zip(points, titles)):
            ax = fig.add_subplot(grid[i, j])
            axes.append(ax)
            matrix = point[i][np.ix_(order, order)]
            image = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1)
            if i == 0:
                ax.set_title(f"{title}\n{meta['images']:,} images · {meta['groups']:,} groups", fontsize=10)
            ax.set_xticks(range(10))
            ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
            ax.set_yticks(range(10))
            ax.set_yticklabels(labels, fontsize=8)
            ax.tick_params(length=0)
            if j == 0:
                ax.set_ylabel(f"{kind} ({symbol})", fontsize=11, labelpad=9)
            for row in range(10):
                for col in range(10):
                    value = matrix[row, col]
                    ax.text(col, row, f"{value:.2f}", fontsize=6.5, ha="center", va="center",
                            color="white" if abs(value) >= .64 else "#1a1c20")
            for spine in ax.spines.values():
                spine.set_visible(False)
    fig.colorbar(image, cax=fig.add_subplot(grid[:, 3]), ticks=np.arange(-1, 1.01, .5))
    fig.canvas.draw()
    boxes = [ax.get_window_extent() for ax in axes]
    width = [box.width for box in boxes]
    height = [box.height for box in boxes]
    assert np.ptp(width) * 72 / fig.dpi < 1.5 and np.ptp(height) * 72 / fig.dpi < 1.5
    for extension in ("png",):
        fig.savefig(OUT / f"style-correlations.{extension}", dpi=220)
    plt.close(fig)
    return [STYLES[i] for i in order]


def main():
    omni = read(OMNI)
    kodak = read(KODAK)
    subset = [row for row in omni if row["style"] in STYLES]
    assert (len(omni), len(subset), len(kodak)) == (2605, 1233, 1920)
    assert len({row["id"] for row in omni}) == len(omni)
    assert len({row["id"] for row in kodak}) == len(kodak)
    assert len({(row["source"], row["style"], row["tag"]) for row in kodak}) == len(kodak)
    assert [len({row[key] for row in kodak}) for key in ("source", "style", "tag")] == [24, 10, 8]
    assert {row["style"] for row in kodak} == set(STYLES)
    datasets = [
        ("omni-full", omni, "", "group"),
        ("omni-new10", subset, "", "group"),
        ("kodak24-r03", kodak, "nr_r03_prediction_", "source"),
    ]
    conditional = {name: within_strata(name, rows, prefix, ("style", "tag") if name == "kodak24-r03" else ("style",))
                   for name, rows, prefix, _ in datasets}
    analyses = [analyze(*dataset) for dataset in datasets]
    order = heatmaps(analyses)
    receipt = {
        "inputs": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (OMNI, KODAK)},
        "within_strata": conditional,
        "bootstrap_replicates": REPS,
        "seed": SEED,
        "display_order": order,
        "results": {dataset[0]: analysis[1] for dataset, analysis in zip(datasets, analyses)},
    }
    (OUT / "summary.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()





