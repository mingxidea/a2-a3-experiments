"""Render the R03 Kodak24 figures from the released source-bootstrap tables."""
import argparse
import json
from pathlib import Path
import warnings

import matplotlib

matplotlib.use("Agg")
from matplotlib import colors, font_manager, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np

import fr_r03_io as io

BLUE, ORANGE, GREEN, PURPLE, GRAY = "#0072B2", "#D55E00", "#008467", "#854B81", "#687780"
INK, MUTED, SHADE = "#1D2B34", "#48606E", "#EDF4F8"
SERIES = {
    io.STYLE: ("FR 纯风格头", ORANGE, "o", "-"),
    io.JOINT: ("FR 联合分", PURPLE, "s", "--"),
    io.NR: ("NR 风格头", GRAY, "^", "-."),
    io.CONTENT: ("FR 内容头", BLUE, "o", "-"),
    "dino_mix": ("DINOv2-Spatial", GREEN, "s", "--"),
    "csd_top1": ("CSD Top-1", GREEN, "o", "-"),
    io.FS: ("FR 纯风格", ORANGE, "o", "-"),
    io.JS: ("FR 联合", PURPLE, "s", "--"),
    io.NS: ("NR 风格", GRAY, "^", "-."),
}
STYLE_COLORS = [
    "#0072B2",
    "#D55E00",
    "#008467",
    "#AA5289",
    "#AE7600",
    "#4D719B",
    "#8C4D29",
    "#1B948C",
    "#654A9A",
    "#525252",
]
MONO_LABEL = {
    io.CONTENT: "FR 内容头",
    io.STYLE: "FR 纯风格头",
    io.JOINT: "FR 联合分",
    "dino_mix": "DINOv2-Spatial",
    "lpips_cpu": "LPIPS（低优）",
    "official_topiq_nr_cpu": "官方 TOPIQ-NR",
    io.NR: "NR 风格头",
}
RATE_X = "平均实际安装码率（bpp，对数刻度）"
RATE_NOTE = "浅蓝底纹标出 0.015 bpp 以下区间。空心菱形为纯文本档。置信带按 24 张源图配对重采样 10,000 次。"


def typography():
    families = {f.name for f in font_manager.fontManager.ttflist}
    cjk = next(
        (f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans CN", "SimHei") if f in families),
        None,
    )
    if not cjk:
        raise ValueError("A Simplified Chinese font is required")
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans", cjk],
            "font.size": 9,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.labelcolor": MUTED,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": "#84919A",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
            "savefig.dpi": 300,
            "axes.titlesize": 11,
            "legend.fontsize": 8.5,
        }
    )
    warnings.filterwarnings("error", message=r"Glyph .* missing from font.*")


def heading(fig, title, subtitle):
    fig.text(0.064, 0.967, title, fontsize=19, weight="bold", va="top")
    fig.text(0.065, 0.910, subtitle, fontsize=10, color=MUTED, va="top")


def panel(ax, title):
    ax.set_title(title, loc="left", weight="bold", pad=10)
    ax.tick_params(length=3.0, labelsize=8)
    ax.grid(axis="y", lw=0.65, color="#DDE4E8")
    ax.set_axisbelow(True)


def rate_axis(ax, title):
    panel(ax, title)
    ax.set_xscale("log")
    ax.set_xlim(0.00198, 0.247)
    ticks = [0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.22]
    ax.set_xticks(ticks, [f"{x:g}" for x in ticks])
    ax.tick_params(axis="x", labelsize=7.7)
    ax.minorticks_off()
    ax.axvspan(0.00198, 0.015, facecolor=SHADE, zorder=-3)
    ax.axvline(0.015, c="#8AA9B9", ls=":", lw=1, zorder=0)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(4))
    ax.margins(y=0.16)


def series(ax, summary, metric, scale=1):
    name, color, marker, linestyle = SERIES[metric]
    x = np.array([float(r["installed_bpp_mean"]) for r in summary])
    y, lo, hi = (
        np.array([[float(r[metric + "_" + k]) for r in summary] for k in ("mean", "ci95_low", "ci95_high")])
        * scale
    )
    ax.fill_between(x, lo, hi, color=color, alpha=0.11, lw=0)
    (line,) = ax.plot(
        x,
        y,
        color=color,
        lw=1.7,
        ls=linestyle,
        marker=marker,
        markevery=range(1, len(x)),
        ms=4.3,
        mec="white",
        mew=0.5,
        label=name,
        zorder=3,
    )
    ax.plot(x[0], y[0], "D", ms=5.5, mfc="white", mec=color, mew=1.25, zorder=4)
    return line


def save(fig, out, name):
    fig.savefig(out / (name + ".png"), dpi=300, facecolor="white")
    fig.savefig(
        out / (name + ".pdf"),
        facecolor="white",
        metadata={"Title": name, "CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


def below(ax, handles, columns, y=-0.19):
    return ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(-0.015, y),
        ncol=columns,
        borderaxespad=0,
        columnspacing=1.0,
        handlelength=2.2,
        handletextpad=0.45,
    )


def overview(out, summary, mono):
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.8))
    fig.subplots_adjust(left=0.13, right=0.92, top=0.817, bottom=0.165, hspace=0.88, wspace=0.33)
    heading(fig, "冻结 FR R03 的风格与内容响应", "Kodak24  |  12 档实际码率，2,880 张完整接收图，每档 240 张")
    a, b, c, d = axes.flat
    rate_axis(a, "A   目标风格偏好")
    a.set_ylabel("目标风格分")
    below(a, [series(a, summary, m) for m in (io.STYLE, io.JOINT, io.NR)], 3)
    rate_axis(b, "B   内容保真")
    b.set_ylabel("内容分")
    lines = [series(b, summary, m) for m in (io.CONTENT, "dino_mix")]
    below(b, lines, 2)
    key = "   ".join(
        f"{summary[i]['tag']}  {float(summary[i][io.CONTENT+'_mean']):.4f}" for i in (0, 1, 4, 10)
    )
    b.text(0, -0.38, key, transform=b.transAxes, fontsize=7.7, color=BLUE)
    panel(c, "C   跨码率高档占优比例")
    c.grid(False)
    c.grid(axis="x", lw=0.65, color="#DDE4E8")
    full = sorted([r for r in mono if r["scope"] == "full_12"], key=lambda r: -float(r["mean"]))
    for i, r in enumerate(full):
        val, lo, hi = (100 * float(r[k]) for k in ("mean", "ci95_low", "ci95_high"))
        color = SERIES[r["metric"]][1] if r["metric"] in SERIES else GRAY
        c.errorbar(
            val, i, xerr=[[val - lo], [hi - val]], fmt="o", ms=5.5, c=color, elinewidth=1.4, capsize=2.5
        )
    c.set_yticks(range(len(full)), [MONO_LABEL[r["metric"]] for r in full])
    c.set_ylim(len(full) - 0.5, -0.5)
    c.axvline(50, c=GRAY, ls=":", lw=1)
    c.set_xlabel("高档占优（%，15,840 对）")
    rate_axis(d, "D   跨风格选择率与铰链扣分")
    right = d.twinx()
    right.spines["right"].set_visible(True)
    right.set_ylabel("平均扣分", color=GRAY)
    x = np.array([float(r["installed_bpp_mean"]) for r in summary])
    penalty = np.array([float(r[io.HINGE + "_mean"]) for r in summary])
    right.set_ylim(0, max(penalty) * 1.65)
    right.yaxis.set_major_locator(ticker.MaxNLocator(4))
    hlo, hhi = np.array([[float(r[io.HINGE + "_" + k]) for r in summary] for k in ("ci95_low", "ci95_high")])
    right.bar(
        x,
        penalty,
        width=x * 0.115,
        color="#ADB8C0",
        alpha=0.58,
        zorder=1,
        yerr=[penalty - hlo, hhi - penalty],
        error_kw={"ecolor": "#86939B", "elinewidth": 0.65, "capsize": 1.5},
    )
    d.set_zorder(right.get_zorder() + 1)
    d.patch.set_visible(False)
    d.patches[0].set_alpha(0.5)
    d.set_ylabel("跨风格选择率（%）")
    handles = [series(d, summary, m, 100) for m in (io.NS, io.FS, io.JS)]
    below(d, handles + [Patch(color="#BEC8CE", label="铰链扣分")], 2, y=-0.22)
    fig.text(0.13, 0.076, "A、B、D 横轴为" + RATE_X + "。", fontsize=8.5, color=MUTED)
    fig.text(0.13, 0.043, RATE_NOTE, fontsize=8.5, color=MUTED)
    save(fig, out, io.FIGS[0])


def complete(out, summary):
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 7.6))
    fig.subplots_adjust(left=0.095, right=0.963, top=0.808, bottom=0.15, hspace=0.51, wspace=0.24)
    heading(fig, "目标风格与内容评价的十二档曲线", "每个点先在同一源图内等权平均十种目标风格，再对 24 张源图取均值")
    panels = (
        (io.STYLE, "A   Style-TOPIQ-FR R03 · 纯风格分"),
        (io.CONTENT, "B   Style-TOPIQ-FR R03 · 内容分"),
        (io.NR, "C   Style-TOPIQ-NR R03 · 风格分"),
        ("csd_top1", "D   CSD · 目标风格 Top-1 命中率"),
    )
    for ax, (m, name) in zip(axes.flat, panels, strict=True):
        rate_axis(ax, name)
        series(ax, summary, m, 100 if m == "csd_top1" else 1)
        ax.set_ylabel("命中率（%）" if m == "csd_top1" else "分数")
    fig.text(0.53, 0.075, RATE_X, ha="center", fontsize=10)
    fig.text(0.095, 0.031, RATE_NOTE, fontsize=8.5, color=MUTED)
    save(fig, out, io.FIGS[1])


def gains_figure(out, paired, styles):
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.2, 6.65), gridspec_kw={"width_ratios": [1, 1.18]})
    fig.subplots_adjust(left=0.13, right=0.968, top=0.77, bottom=0.315, wspace=0.27)
    heading(fig, "极低码率配对增量与逐风格轨迹", "左图将指标统一为正值代表改善。右图的每个节点均为同一风格的 24 源均值。")
    panel(a, "A   同源、同风格的 240 对增量")
    a.grid(False)
    a.grid(axis="x", color="#DFE6E9", lw=0.7)
    definitions = [
        (io.CONTENT, BLUE, "o", "FR 内容头"),
        (io.STYLE, ORANGE, "s", "FR 纯风格头"),
        ("dino_mix", GREEN, "^", "DINOv2-Spatial"),
        ("lpips_cpu", PURPLE, "D", "−LPIPS"),
    ]
    lookup = {(r["left"], r["right"], r["metric"]): r for r in paired}
    contrasts = io.RATE_PAIRS[:5]
    handles = []
    for j, (m, color, mark, label) in enumerate(definitions):
        for i, (left, right) in enumerate(contrasts):
            r = lookup[left, right, m]
            mid, lo, hi = [1000 * float(r[k]) for k in ("mean", "ci95_low", "ci95_high")]
            if m == "lpips_cpu":
                mid, lo, hi = -mid, -hi, -lo
            y = i + (j - 1.5) * 0.158
            h = a.errorbar(
                mid,
                y,
                xerr=[[mid - lo], [hi - mid]],
                fmt=mark,
                color=color,
                ms=4.7,
                capsize=2.3,
                elinewidth=1.3,
                label=label,
            )
            if i == 0:
                handles.append(h)
    a.axvline(0, color=GRAY, ls=":", lw=1)
    a.set_yticks(range(5), [f"{x} − {y}" for x, y in contrasts])
    a.set_ylim(4.58, -0.58)
    a.set_xlabel("左档相对右档的改善量（× 10⁻³，95% CI）")
    below(a, handles, 2, y=-0.23)
    panel(b, "B   十种目标风格的内容与风格响应")
    b.set_xlabel("FR R03 内容分")
    b.set_ylabel("FR R03 纯风格分")
    lookup = {(r["style"], r["tag"]): r for r in styles}
    legend = []
    for style, color in zip(io.STYLES, STYLE_COLORS, strict=True):
        steps = [lookup[style, t] for t in ("R_text", "R005", "R015", "R220")]
        x = [float(r[io.CONTENT + "_mean"]) for r in steps]
        y = [float(r[io.STYLE + "_mean"]) for r in steps]
        b.plot(x[:3], y[:3], color=color, lw=2.4)
        b.plot(x[2:], y[2:], color=color, lw=1.4, ls="--")
        for i, mark in enumerate(("D", "o", "^", "s")):
            b.plot(
                x[i],
                y[i],
                marker=mark,
                ms=5.5 if i in (0, 3) else 4.0,
                mfc="white" if i == 0 else color,
                mec=color,
                mew=0.9,
                ls="None",
            )
        legend.append(Line2D([], [], color=color, lw=2.2, label=style.replace("_", " ")))
    below(b, legend, 4, y=-0.22)
    fig.text(
        0.13,
        0.077,
        "轨迹节点依次为空心菱形 R_text、圆点 R005、三角 R015、方块 R220。实线表示前三个节点，虚线连接 R015 和 R220。",
        fontsize=9,
        color=MUTED,
    )
    save(fig, out, io.FIGS[2])


def heatmaps(out, styles):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.65))
    fig.subplots_adjust(left=0.094, right=0.972, top=0.778, bottom=0.145, wspace=0.26)
    heading(fig, "十种目标风格在十二档码率下的响应", "左图为内容头原始均值，右图为纯风格分相对各自纯文本档的变化。每格包含 24 张源图。")
    lookup = {(r["style"], r["tag"]): r for r in styles}
    for idx, (ax, m) in enumerate(zip(axes, (io.CONTENT, io.STYLE), strict=True)):
        val = np.array([[float(lookup[s, t][m + "_mean"]) for t in io.TAGS] for s in io.STYLES])
        if idx:
            val = (val - val[:, [0]]) * 1000
            limit = max(abs(val.min()), abs(val.max()))
            norm = colors.Normalize(-limit, limit)
            cmap = "RdBu_r"
            label = "风格分减去 R_text 风格分（× 10⁻³）"
        else:
            norm = colors.Normalize(val.min(), val.max())
            cmap = "viridis"
            label = "FR R03 内容分"
        img = ax.pcolormesh(
            np.arange(13) - 0.5, np.arange(11) - 0.5, val, cmap=cmap, norm=norm, shading="flat"
        )
        ax.set_ylim(9.5, -0.5)
        for (y, x), v in np.ndenumerate(val):
            rgb = np.array(img.cmap(norm(v))[:3])
            lum = np.dot(
                np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4),
                [0.2126, 0.7152, 0.0722],
            )
            cell = f"{v:.3f}" if idx == 0 else ("0.0" if abs(v) < 0.05 else f"{v:+.1f}")
            ax.text(
                x, y, cell, ha="center", va="center", fontsize=6.8, color="black" if lum > 0.2 else "white"
            )
        ax.axvline(3.5, color="white", lw=2)
        ax.set_xticks(range(12), [t.replace("R_text", "文本") for t in io.TAGS], rotation=45, ha="right")
        ax.set_yticks(range(10), [s.replace("_", " ") for s in io.STYLES])
        ax.tick_params(length=0, labelsize=8, pad=4)
        ax.set_title(
            ("A   内容分" if idx == 0 else "B   纯风格分相对纯文本的增量（× 10⁻³）"), loc="left", weight="bold", pad=9
        )
        for side in ax.spines.values():
            side.set_visible(False)
        bar = fig.colorbar(img, ax=ax, orientation="horizontal", fraction=0.055, pad=0.20, aspect=32)
        bar.solids.set_rasterized(False)
        bar.set_label(label, fontsize=9)
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=8)
    fig.text(0.094, 0.044, "白色分隔线左侧为四个新增档位。右图每一单位相当于 0.001 个纯风格分。", fontsize=9, color=MUTED)
    save(fig, out, io.FIGS[3])


def budget_plot(out, rows):
    fig, ax = plt.subplots(figsize=(9.6, 6.4))
    fig.subplots_adjust(left=0.12, right=0.96, top=0.765, bottom=0.267)
    heading(fig, "共同预算下的 FR R03 内容分", "A3 生成十种目标风格，另三种编码器重建原照。各点采用原有 DINOv2-Spatial 前沿所选的 24 源达标设置。")
    panel(ax, "11 个共同码率预算")
    ax.set_xscale("log")
    ax.axvspan(0.005, 0.015, facecolor=SHADE, zorder=-2)
    defs = (
        ("A3", "A3", BLUE, "o"),
        ("vtm_yuv444", "VTM 4:4:4", ORANGE, "s"),
        ("mbt2018", "MBT2018", GREEN, "^"),
        ("cheng2020-anchor", "Cheng2020 Anchor", PURPLE, "D"),
    )
    for codec, label, color, marker in defs:
        group = sorted((r for r in rows if r["codec"] == codec), key=lambda r: float(r["budget"]))
        x = [float(r["budget"]) for r in group]
        mid, lo, hi = np.array(
            [[float(r[io.CONTENT + "_" + k]) for r in group] for k in ("mean", "ci95_low", "ci95_high")]
        )
        ax.fill_between(x, lo, hi, color=color, alpha=0.11, lw=0)
        ax.plot(x, mid, label=label, color=color, marker=marker, lw=1.9, ms=4.8, mec="white", mew=0.6)
    ax.set_xticks(x, [f"{v:g}" for v in x], rotation=25)
    ax.minorticks_off()
    ax.set_ylabel("FR R03 内容分")
    ax.set_xlabel("共同预算上限（bpp，对数刻度）")
    below(ax, ax.get_legend_handles_labels()[0], 4, y=-0.31)
    fig.text(0.12, 0.053, "阴影为 24 源重采样的 95% CI。同一编码设置可在相邻预算被重复选中。", fontsize=9, color=MUTED)
    save(fig, out, io.BENCH_FIG)


def main(out):
    typography()
    receipt = json.loads((out / "inference_receipt.json").read_bytes())
    for n, h in receipt["analysis_outputs_sha256"].items():
        io.require(io.sha(out / n) == h, f"Changed analysis table: {n}")
    summary = io.read_csv(out / io.SUMMARY)
    styles = io.read_csv(out / io.BY_STYLE)
    overview(out, summary, io.read_csv(out / io.MONO))
    complete(out, summary)
    gains_figure(out, io.read_csv(out / io.GAINS), styles)
    heatmaps(out, styles)
    names = list(io.FIGS)
    if receipt["baseline"]["status"] == "scored":
        budget_plot(out, io.read_csv(out / io.BENCH))
        names.append(io.BENCH_FIG)
    receipt["figure_outputs_sha256"] = {
        n + ext: io.sha(out / (n + ext)) for n in names for ext in (".png", ".pdf")
    }
    io.write_json(out / "inference_receipt.json", receipt)
    print(f"Exported {len(names)} PNG/PDF pairs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=io.HERE)
    main(p.parse_args().out)
