"""Plot frozen Style-TOPIQ-NR R03 scores for 24 Kodak sources and ten target styles."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import NullLocator
import numpy as np

from gen_metric_figures import HERE, TAGS, SOURCES, BLUE, read, save, style

STYLES = ("Vector", "Pop_Art", "LEGO", "Line", "Poly", "Origami", "Oil_Painting",
          "3D_Chibi", "Rick_Morty", "Ghibli")
SCORE = "nr_r03_target_style_score"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=HERE.parents[3] / "results/A4/kodak-final/evaluation/kodak24_8rate_full_metrics_r03.csv")
    args = parser.parse_args()
    a6 = HERE.parent
    rows = read(a6 / "a3_ultralow_points.csv") + read(args.archive)
    keyed = {(r["source"], r["tag"], r["style"]): r for r in rows}
    assert len(rows) == len(keyed) == 2880
    summary = {r["tag"]: r for r in read(a6 / "summary_12rate_full_spectrum.csv")}
    scores = np.empty((len(SOURCES), len(STYLES), len(TAGS)))
    for i, source in enumerate(SOURCES):
        for j, target in enumerate(STYLES):
            for k, tag in enumerate(TAGS):
                row = keyed[source, tag, target]
                scores[i,j,k] = float(row[SCORE])
                assert np.isclose(scores[i,j,k], float(row["nr_r03_prediction_" + target]), atol=1e-7, rtol=0)
    cells = scores.mean(axis=0)
    by_source = scores.mean(axis=1)
    means = by_source.mean(axis=0)
    draws = np.random.default_rng(20261208).integers(0, len(SOURCES), (10000, len(SOURCES)))
    low, high = np.quantile(by_source[draws].mean(axis=1), [.025, .975], axis=0)
    for values, suffix in [(means, "_mean"), (low, "_ci95_low"), (high, "_ci95_high")]:
        np.testing.assert_allclose(values, [float(summary[t][SCORE + suffix]) for t in TAGS], rtol=0, atol=1e-8)
    rates = [float(summary[t]["installed_bpp_mean"]) for t in TAGS]
    style()
    fig = plt.figure(figsize=(12.6, 8.8))
    fig.text(.07,.961,"自研 Style-TOPIQ-NR R03",fontsize=21,weight="bold")
    fig.text(.07,.923,"接收端风格匹配分  ·  Kodak24  ·  10 种目标风格  ·  12 档实际码率",fontsize=11,color="#506674")
    ax = fig.add_axes([.12,.635,.82,.20])
    ax.set_title("十种目标风格的平均匹配分",loc="left",weight="bold",pad=8)
    ax.set_xscale("log")
    ax.fill_between(rates,low,high,color="#bfd7e0",alpha=.7,label="24 源 bootstrap 95% 区间")
    ax.plot(rates,means,color=BLUE,marker="o",ms=4,lw=2,label="均值")
    ax.plot(rates[0],means[0],"D",mfc="white",mec=BLUE,ms=6,label="纯文本档")
    ticks=[.003,.005,.01,.02,.055,.12,.22]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("平均实际 bpp（风格已安装，对数刻度）")
    ax.grid(axis="y",alpha=.18)
    ax.legend(ncol=3,fontsize=8,frameon=False,loc="upper right")
    hm = fig.add_axes([.125,.115,.815,.365])
    hm.set_title("各目标风格的匹配分（每格 24 张源图的均值）",loc="left",weight="bold",pad=9)
    colors=LinearSegmentedColormap.from_list("style_score",["#f3f6f2","#bdd7d3","#6ba8aa","#1d5868"])
    hm.imshow(cells,aspect="auto",cmap=colors)
    hm.set_xticks(range(len(TAGS)),["纯文本" if t=="R_text" else t for t in TAGS])
    hm.set_yticks(range(len(STYLES)),[s.replace("_"," ") for s in STYLES])
    hm.tick_params(length=0,labelsize=9,pad=5)
    for spine in hm.spines.values():
        spine.set_visible(False)
    mid = (cells.min() + cells.max())/2
    for j in range(len(STYLES)):
        for k in range(len(TAGS)):
            hm.text(k,j,f"{cells[j,k]:.3f}",ha="center",va="center",fontsize=8,
                    color="white" if cells[j,k]>mid+.15*(cells.max()-cells.min()) else "#17313b")
    fig.text(.125,.038,"分数越高，模型预测图像越符合该目标风格。热图颜色越深，分数越高。",fontsize=9,color="#506674")
    save(fig,HERE,"05_our_style_topiq_nr")
    with (HERE/"05_our_style_topiq_nr.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["style","tag","mean_installed_bpp","sources","mean_target_score"])
        for j,label in enumerate(STYLES):
            for k,tag in enumerate(TAGS):
                writer.writerow([label,tag,rates[k],len(SOURCES),cells[j,k]])


if __name__ == "__main__":
    main()

