"""Render the Kodak24 FR, NR and budget figures from the pinned A4/A6 measurements."""
import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
import numpy as np

HERE = Path(__file__).resolve().parent
TAGS = ("R_text", "R005", "R0075", "R010", "R015", "R020", "R035", "R055", "R080", "R120", "R160", "R220")
SPARSE = ("R020", "R055", "R120", "R160")
SOURCES = [f"kodim{i:02}" for i in range(1, 25)]
STYLES = {"Vector","Pop_Art","LEGO","Line","Poly","Origami","Oil_Painting","3D_Chibi","Rick_Morty","Ghibli"}
ARCHIVE_METRICS = ("psnr_db", "ssim", "dists", "qualiclip", "qrealign", "fr_r03_target_style_score")
A6_METRICS = ("dino_mix","lpips_cpu","clip_i_cpu","official_topiq_nr_cpu","liqe_cpu","nr_r03_target_style_score","csd_top1")
A3_COLOR = "#D55E00"
SECONDARY = "#0072B2"
PAPER = "white"
MUTED = "0.32"
CODECS = {
    "A3": ("A3 风格建模", A3_COLOR, "o"),
    "vtm_yuv444": ("VTM 4:4:4", "#56B4E9", "s"),
    "mbt2018": ("MBT2018", "#009E73", "^"),
    "cheng2020-anchor": ("Cheng2020 Anchor", "#7F7F7F", "D"),
}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def prepare(a6, archive):
    # The Git object ID is independent of the local checkout path.
    blob = archive.read_bytes()
    git_id = hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest()
    if git_id != "44e48d6c2c95bd29447557a4de7fd6ab2b07fb7b":
        raise ValueError("Historical table differs from the frozen A4 Git object")
    summary = {r["tag"]: r for r in read(a6 / "summary_12rate_full_spectrum.csv")}
    assert set(summary) == set(TAGS)
    data = defaultdict(dict)
    for t in TAGS:
        r = summary[t]
        assert (int(r["sources"]), int(r["styles"]), int(r["images"])) == (24,10,240)
        for m in A6_METRICS:
            data[m][t] = tuple(float(r[m + suf]) for suf in ("_mean","_ci95_low","_ci95_high"))
    draws = np.random.default_rng(20261208).integers(0,24,(10000,24))
    historical = read(archive)
    assert len(historical) == len({(r["source"],r["tag"],r["style"]) for r in historical}) == 1920
    for m in (*ARCHIVE_METRICS, "dino_mix"):
        for t in TAGS[4:]:
            per_source = defaultdict(dict)
            for r in historical:
                if r["tag"] == t and r[m].strip():
                    per_source[r["source"]][r["style"]] = float(r[m])
            if not per_source:
                continue
            assert set(per_source) == set(SOURCES) and all(set(x) == STYLES for x in per_source.values())
            means = np.array([np.mean(list(per_source[src].values())) for src in SOURCES])
            vals = (means.mean(), *np.quantile(means[draws].mean(axis=1), [.025,.975]))
            assert np.isfinite(vals).all()
            if m == "dino_mix":
                np.testing.assert_allclose(vals, data[m][t], atol=1e-8, rtol=0)
            else:
                data[m][t] = vals
    for m in ARCHIVE_METRICS:
        assert set(data[m]) == set(TAGS[4:] if m.startswith("fr_r03") else SPARSE)
    rates = {t: float(summary[t]["installed_bpp_mean"]) for t in TAGS}
    return data, rates


def style():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Microsoft YaHei","Noto Sans CJK SC","Source Han Sans CN","SimHei") if f in installed), None)
    if not family:
        raise RuntimeError("Install a Simplified Chinese font, e.g. Noto Sans CJK SC")
    plt.rcParams.update({"font.family":["DejaVu Sans",family], "font.size":8.5, "pdf.fonttype":42,
                         "ps.fonttype":42,"axes.unicode_minus":False,"text.color":"black",
                         "axes.labelcolor":"black","xtick.color":"black","ytick.color":"black",
                         "axes.spines.top":False,"axes.spines.right":False})


def structure(title, sub, rows, cols, cross=False):
    height = {1:4.5,2:7.0}[rows]
    fig, axes = plt.subplots(rows,cols,figsize=(12 if cols==3 else 10.4,height),squeeze=False)
    fig.patch.set_facecolor(PAPER)
    fig.subplots_adjust(left=.078,right=.978,top=.70 if rows==1 else .81,
                        bottom=.26 if rows==1 else (.19 if cross else .165),hspace=.61 if cross else .58,wspace=.32)
    fig.text(.062,.955,title,fontsize=14,weight="bold",va="top")
    fig.text(.064,.855 if rows==1 else .891,sub,fontsize=8.5,color=MUTED,va="top")
    return fig, axes.ravel()


def base_axis(ax, title, lower=.002):
    ax.set_title(title, loc="left", fontsize=10, weight="bold", pad=7)
    ax.set_xscale("log")
    ax.set_xlim(lower, .24)
    ticks = [.005, .015, .035, .080, .120, .220]
    ax.set_xticks(ticks, [f"{x:g}" for x in ticks])
    ax.minorticks_off()
    ax.tick_params(labelsize=8)
    ax.tick_params(axis="x", labelsize=7.3)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
    ax.grid(axis="y", color="0.85", lw=.6, alpha=.8)
    ax.set_axisbelow(True)
    for guide in (.005, .015, .120):
        ax.axvline(guide, color="0.55", lw=.8, ls=(0, (1, 2.2)), zorder=0)


def rate_curve(ax, x, mid, lo, hi, tags, color=A3_COLOR):
    mask = np.asarray(tags) != "R_text"
    ax.fill_between(x[mask], lo[mask], hi[mask], color=color, alpha=.15, lw=0)
    ax.plot(x[mask], mid[mask], color=color, lw=2.2, marker="o", ms=4.6,
            mec="white", mew=.6, zorder=4)
    if not mask.all():
        ax.errorbar(x[~mask], mid[~mask], yerr=[mid[~mask]-lo[~mask], hi[~mask]-mid[~mask]],
                    fmt="D", ms=6, mfc="white", mec=color, mew=1.3, ecolor=color,
                    elinewidth=.8, capsize=2, zorder=5)


def save(fig, dest, name):
    fig.savefig(dest/(name+".png"), dpi=300,facecolor=PAPER)
    fig.savefig(dest/(name+".pdf"), facecolor=PAPER)
    plt.close(fig)


def metric_fig(data, rates, dest, name, title, sub, panels, cols):
    rows = len(panels)//cols
    fig, axes = structure(title, sub, rows, cols)
    for index, (ax, (key, label)) in enumerate(zip(axes, panels)):
        tags = [t for t in TAGS if t in data[key]]
        x = np.array([rates[t] for t in tags])
        factor = 100 if key=="csd_top1" else 1
        mid, lo, hi = np.array([data[key][t] for t in tags]).T*factor
        base_axis(ax, f"({chr(97 + index)}) {label}")
        color = SECONDARY if key in ("csd_top1", "liqe_cpu") else A3_COLOR
        if len(tags) == 4:
            ax.errorbar(x, mid, yerr=[mid-lo,hi-mid], fmt="o", color=color, capsize=3,
                        ms=4.6, mec="white", mew=.6)
        else:
            rate_curve(ax, x, mid, lo, hi, tags, color)
        ax.margins(y=.17)
    fig.text(.51,.153 if rows==1 else .095,"平均实际码率（风格已安装，bpp，对数刻度）",ha="center",fontsize=9.3)
    fig.text(.064,.045,"竖虚线标示 0.005、0.015、0.120 bpp。空心菱形为纯文本档。误差带或误差棒为按 24 张源图重采样的 95% 置信区间。",fontsize=8.2,color=MUTED)
    save(fig,dest,name)


def comparison(a6, dest):
    records = read(a6/"benchmark_005_to_220_frontiers.csv")
    budgets = sorted({float(r["budget"]) for r in records})
    assert len(records)==44 and len(budgets)==11
    fig, axes = structure("同一传输预算下，四种方法的内容与画质评分",
                          "A3 生成目标风格图；VVC 与 CompressAI 重建原照。每个设置均须让全部 24 张源图通过预算上限。",2,2,True)
    metrics = (("dino_mix_mean","DINOv2 空间内容相似度 ↑"),("lpips_mean","LPIPS 感知距离 ↓"),
               ("official_topiq_nr_mean","官方 TOPIQ-NR 技术画质 ↑"),("liqe_mean","LIQE 技术画质 ↑"))
    for index, (ax, (metric, label)) in enumerate(zip(axes, metrics)):
        base_axis(ax, f"({chr(97 + index)}) {label}", lower=.0044)
        for codec,(human,color,marker) in CODECS.items():
            part=sorted((r for r in records if r["codec"]==codec),key=lambda r:float(r["budget"]))
            assert [float(r["budget"]) for r in part]==budgets
            assert all(int(r["coverage_sources"])==24 and float(r["actual_bpp_max"])<=float(r["budget"])+1e-12 and r["selected_by"]=="dino_mix" for r in part)
            ax.plot(budgets,[float(r[metric]) for r in part],label=human,color=color,
                    marker=marker, lw=2.2 if codec=="A3" else 1.0, ms=4.6 if codec=="A3" else 3.1)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.51,.050),
               ncol=4,frameon=False,fontsize=9)
    fig.text(.51,.116,"逐图码率上限（bpp，对数刻度）",ha="center")
    fig.text(.064,.044,"每种方法在各预算内按平均 DINO 分选定一个设置，四个面板沿用同一设置。实际平均码率可以低于横轴标注的上限。",fontsize=8.2,color=MUTED)
    save(fig,dest,"04_codec_budgets")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a6",type=Path,default=HERE.parent)
    parser.add_argument("--archive",type=Path,default=HERE.parents[3]/"results/A4/kodak-final/evaluation/kodak24_8rate_full_metrics_r03.csv")
    parser.add_argument("--out",type=Path,default=HERE)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    style()
    data,rates=prepare(args.a6,args.archive)
    metric_fig(data,rates,args.out,"01_full_reference","全参考评价：风格化图像保留了多少原照内容？",
               "参考图为同一张 Kodak 原照。上排覆盖 12 档，下排 4 个档位有完整实测；每个点含 24 张源图 × 10 种风格。",
               [("dino_mix","DINOv2 空间内容相似度 ↑"),("lpips_cpu","LPIPS 感知距离 ↓"),("clip_i_cpu","CLIP-I 图像相似度 ↑"),
                ("psnr_db","PSNR（dB）↑"),("ssim","SSIM 结构相似性 ↑"),("dists","DISTS 结构与纹理距离 ↓")],3)
    metric_fig(data,rates,args.out,"02_no_reference","无参考画质：接收图本身的技术质量",
               "四项指标均只读取接收图。官方 TOPIQ-NR、LIQE 覆盖 12 档；QualiCLIP、Q-ReAlign 各有 4 档完整实测。",
               [("official_topiq_nr_cpu","官方 TOPIQ-NR ↑"),("liqe_cpu","LIQE ↑"),
                ("qualiclip","QualiCLIP ↑"),("qrealign","Q-ReAlign ↑")],2)
    metric_fig(data,rates,args.out,"03_target_style","目标风格评价：全参考与无参考模型",
               "R03 的 FR 风格头读取原照与接收图（8 档），NR 风格头仅读取接收图（12 档）。CSD 统计目标风格在 22 类中的首位命中率。",
               [("fr_r03_target_style_score","Style-TOPIQ-FR · 目标风格分 ↑"),
                ("nr_r03_target_style_score","Style-TOPIQ-NR · 目标风格分 ↑"),("csd_top1","CSD · Top-1 命中率（%）↑")],3)
    comparison(args.a6,args.out)
    with (args.out/"metric_points.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["metric","tag","installed_bpp_mean","mean","ci95_low","ci95_high","sources","styles","images"])
        for metric, values in data.items():
            for tag in TAGS:
                if tag in values:
                    writer.writerow([metric,tag,rates[tag],*values[tag],24,10,240])


if __name__=="__main__":
    main()


