"""Paired changes in the ten frozen Kodak preference heads across the eight original rates."""
import csv
import gzip
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
TAGS = "R015 R020 R035 R055 R080 R120 R160 R220".split()
STYLES = "Vector Pop_Art LEGO Line Poly Origami Oil_Painting 3D_Chibi Rick_Morty Ghibli".split()
SOURCES = [f"kodim{i:02}" for i in range(1, 25)]
FIELDS = ["nr_r03_prediction_" + s for s in STYLES]


def index(path):
    with (gzip.open(path, "rt", encoding="utf-8-sig", newline="") if path.suffix == ".gz" else path.open(encoding="utf-8-sig", newline="")) as f:
        records = list(csv.DictReader(f))
    rows = {(r["source"], r["style"], r["tag"]): r for r in records}
    assert len(rows) == len(records)
    return rows


def centered_ranks(blocks):
    ranks = rankdata(blocks, axis=-2, method="average")
    return ranks - ranks.mean(axis=-2, keepdims=True)


def main():
    frozen = index(ROOT / "results/weekly-1210-fr/inputs/kodak24-static-12rate.csv.gz")
    plan = index(ROOT / "results/weekly-1210-style-correlations/kodak-r03-input.csv")
    assert len(plan) == 1920
    gains = []
    by_interval = []
    for target in STYLES:
        for low, high in zip(TAGS, TAGS[1:]):
            deltas = []
            for source in SOURCES:
                lo, hi = (frozen[source, target, tag] for tag in (low, high))
                assert float(hi["installed_bpp"]) > float(lo["installed_bpp"])
                for tag, row in ((low, lo), (high, hi)):
                    assert all(float(row[k]) == float(plan[source, target, tag][k]) for k in FIELDS)
                deltas.append([float(hi[k]) - float(lo[k]) for k in [*FIELDS, "psnr_db", "dino_mix"]])
            block = np.array(deltas)
            gains.append(block[:, :10])
            psnr_gain = block[:, 10] > 0
            style_gain = block[:, STYLES.index(target)] > 0
            dino_gain = block[:, 11] > 0
            by_interval.append(dict(target=target, low=low, high=high, source_pairs=len(SOURCES),
                                    psnr_up=int(psnr_gain.sum()), target_r03_up=int(style_gain.sum()),
                                    psnr_and_target_up=int((psnr_gain & style_gain).sum()),
                                    psnr_up_target_down=int((psnr_gain & (block[:, STYLES.index(target)] < 0)).sum()),
                                    dino_up=int(dino_gain.sum()),
                                    dino_and_target_up=int((dino_gain & style_gain).sum())))
    gains = np.array(gains)
    point = np.corrcoef(centered_ranks(gains).reshape(-1, 10).T)
    with (OUT / "kodak24-rate-change-conditional-rho.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["style", *STYLES])
        for s, row in zip(STYLES, point):
            w.writerow([s, *row])
    with (OUT / "kodak24-rate-change-fr.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=by_interval[0].keys())
        w.writeheader()
        w.writerows(by_interval)
    rng = np.random.default_rng(20261210)
    draws = rng.integers(24, size=(3000, 24))
    # Bootstrap whole source panels. Within each interval and target, rerank each replicate.
    corr = []
    for sample in draws:
        centered = centered_ranks(gains[:, sample, :]).reshape(-1, 10)
        corr.append(np.corrcoef(centered.T))
    bounds = np.quantile(corr, [0.025, 0.975], axis=0)
    with (OUT / "kodak24-rate-change-pairs.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["style_1", "style_2", "rho", "source_bootstrap_lower", "source_bootstrap_upper"])
        for i, s in enumerate(STYLES):
            for j in range(i+1, len(STYLES)):
                w.writerow([s, STYLES[j], point[i,j], *bounds[:, i,j]])


if __name__ == "__main__":
    main()
