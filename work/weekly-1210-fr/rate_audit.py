"""Paired actual-rate audit of the twelve frozen operating points."""
import csv
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "results/A7/metrics-and-complexity/kodak24_12rate_complete_all_metrics.csv"
OUT = ROOT / "results/weekly-1210-fr/baseline_adjacent_pairs.csv"
METRICS = {"psnr_db": 1, "ssim": 1, "ms_ssim": 1, "dists": -1,
           "dino_mix": 1, "lpips_cpu": -1, "nr_r03_target_style_score": 1}

def main():
    with INPUT.open(encoding="utf-8-sig", newline="") as file:
        records = list(csv.DictReader(file))
    data = {(r["source"],r["style"],r["tag"]):r for r in records}
    sources = sorted({k[0] for k in data})
    styles = sorted({k[1] for k in data})
    tags = sorted({k[2] for k in data},key=lambda t:float(data[sources[0],styles[0],t]["installed_bpp"]))
    assert len(data)==len(records)==len(sources)*len(styles)*len(tags)==2880
    rng = np.random.default_rng(20261210)
    boot = rng.integers(len(sources),size=(10000,len(sources)))
    rows = []
    for lo,hi in zip(tags,tags[1:]):
        for m,sign in METRICS.items():
            change = np.array([[float(data[s,y,hi][m])-float(data[s,y,lo][m])
                                for y in styles] for s in sources])
            favorable = (sign*change>0).mean(axis=1)
            source_delta = change.mean(axis=1)
            ci = np.quantile(source_delta[boot].mean(axis=1),[.025,.975])
            win_ci = np.quantile(favorable[boot].mean(axis=1),[.025,.975])
            rows.append(dict(low=lo,high=hi,metric=m,n_images=change.size,n_sources=len(sources),
                             raw_delta=change.mean(),delta_lo95=ci[0],delta_hi95=ci[1],
                             favorable_fraction=favorable.mean(),win_lo95=win_ci[0],win_hi95=win_ci[1]))
    OUT.parent.mkdir(exist_ok=True,parents=True)
    with OUT.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

if __name__ == "__main__":
    main()
