#!/usr/bin/env python3
"""make_figures.py -- 2x2 ultra-low-rate Pareto figure for the A6 paper.

Works off whatever aggregate CSVs are present:
  * A3 arm  : summary_12rate_full_spectrum.csv (12 rates incl. R_text anchor),
              else preview_archived8/summary_8rate_full_spectrum.csv (8 rates),
              else the published A5 table1 (8 rates).
  * codecs  : frontier_settings_all.csv (per-setting, per-metric 24-source stats)
              else benchmark_kodak24_8rate_frontiers.csv from A5.

Panels
  (a) installed_bpp vs dino_mix                    (higher better)
  (b) installed_bpp vs lpips_cpu                   (lower better)
  (c) installed_bpp vs official_topiq_nr_cpu (left) and liqe_cpu (right)
  (d) installed_bpp vs nr_r03_target_style_score (left) and csd_top1 (right)

Conventional-codec frontiers are thin muted lines (nondominated means among
settings measured on all 24 sources, ordered by actual mean installed bpp); the A3 arm is a bold line
with a shaded 95% paired-bootstrap CI band.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate_a6 import TAGS_12, parse_tag_budget  # noqa: E402

HERE = Path(__file__).resolve().parent
A3_COLOR = "#D55E00"          # Okabe-Ito vermillion (colour-blind safe)
CODEC_STYLE = (
    ("vtm_yuv444", "VTM 4:4:4", "#56B4E9", "s"),
    ("mbt2018", "MBT2018", "#009E73", "^"),
    ("cheng2020-anchor", "Cheng2020-A", "#7F7F7F", "D"),
)
GUIDES = (0.005, 0.015, 0.120)
XLIM = (0.002, 0.24)

METRIC_ALIASES = {
    "lpips": "lpips_cpu", "lpips_cpu": "lpips_cpu",
    "official_topiq_nr": "official_topiq_nr_cpu",
    "official_topiq_nr_cpu": "official_topiq_nr_cpu",
    "topiq_nr": "official_topiq_nr_cpu", "topiq_nr_cpu": "official_topiq_nr_cpu",
    "liqe": "liqe_cpu", "liqe_cpu": "liqe_cpu",
    "dino_mix": "dino_mix", "dino_cls": "dino_cls",
}


def read_rows(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return [dict(r) for r in csv.DictReader(f)]


def fnum(row, key, default=float("nan")):
    v = row.get(key, "")
    if v is None or str(v).strip() == "":
        return default
    try:
        return float(v)
    except ValueError:
        return default


def codec_family_of(row):
    fam = (row.get("codec_family") or "").strip()
    if fam:
        return fam
    name = f"{row.get('codec', '')} {row.get('variant', '')}".lower()
    if "a3" in name:
        return "A3"
    if "vtm" in name:
        return "vtm_yuv444"
    if "mbt" in name:
        return "mbt2018"
    if "cheng" in name:
        return "cheng2020-anchor"
    return row.get("codec", "unknown")


def load_summary(path):
    rows = read_rows(path)
    for r in rows:
        if "budget" not in r or str(r.get("budget", "")).strip() == "":
            r["budget"] = parse_tag_budget(r["tag"])
        else:
            r["budget"] = float(r["budget"])
        r["_anchor"] = (r["tag"].lower() in ("r_text", "rtext")
                        or r["budget"] <= 0.0)
    rows.sort(key=lambda r: fnum(r, "installed_bpp_mean"))
    return rows


def load_frontier_settings(path):
    """long table: one row per (codec, setting, metric) with 24-source stats."""
    rows = read_rows(path)
    out = []
    for r in rows:
        met = METRIC_ALIASES.get(r.get("metric", "").strip(), r.get("metric"))
        if met not in ("dino_mix", "lpips_cpu", "official_topiq_nr_cpu", "liqe_cpu",
                       "dino_cls"):
            continue
        cov = int(float(r.get("coverage_sources", 24) or 24))
        out.append({
            "family": codec_family_of(r), "codec": r.get("codec", ""),
            "setting": r.get("setting", ""), "metric": met,
            "mean_bpp": fnum(r, "mean_bpp"), "max_bpp": fnum(r, "max_bpp"),
            "mean": fnum(r, "mean"), "coverage": cov,
        })
    return out


def load_legacy_frontiers(path):
    """published benchmark_kodak24_8rate_frontiers.csv (all settings cover 24)."""
    out = []
    for r in read_rows(path):
        met = METRIC_ALIASES.get(r.get("metric", "").strip(), r.get("metric"))
        if met not in ("dino_mix", "lpips_cpu", "official_topiq_nr_cpu", "liqe_cpu"):
            continue
        out.append({
            "family": codec_family_of(r), "codec": r.get("codec", ""),
            "setting": r.get("setting", ""), "metric": met,
            "mean_bpp": fnum(r, "mean_bpp"), "max_bpp": fnum(r, "max_bpp"),
            "mean": fnum(r, "mean"), "coverage": 24,
        })
    return out


def envelope(cells, metric):
    """Nondominated measured (mean rate, mean score) of complete settings."""
    sign = -1.0 if metric == "lpips_cpu" else 1.0
    kept = []
    for c in sorted(cells, key=lambda c: (c["mean_bpp"], -sign * c["mean"])):
        if not np.isfinite(c["mean"]) or not np.isfinite(c["mean_bpp"]):
            continue
        if c["mean_bpp"] > XLIM[1]:
            continue
        if not kept or sign * c["mean"] > sign * kept[-1]["mean"]:
            kept.append(c)
    return kept


def style_axes(ax, xmin):
    ax.set_xscale("log")
    ax.set_xlim(xmin, XLIM[1])
    ax.set_xticks([0.005, 0.015, 0.035, 0.080, 0.120, 0.220])
    ax.set_xticklabels(["0.005", "0.015", "0.035", "0.080", "0.120", "0.220"])
    ax.minorticks_off()
    ax.grid(axis="y", color="0.85", lw=0.6, alpha=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.tick_params(axis="x", labelsize=7.3)


def add_guides(ax, labels=False):
    trans = blended_transform_factory(ax.transData, ax.transAxes)
    for xv in GUIDES:
        ax.axvline(xv, color="0.55", lw=0.8, ls=(0, (1, 2.2)), zorder=0)
    if not labels:
        return
    for xv, dy, ha in ((0.005, 0.985, "left"), (0.015, 0.985, "left"),
                       (0.120, 0.985, "right")):
        ax.text(xv * (1.06 if ha == "left" else 0.94), dy, f"{xv:g} bpp",
                transform=trans, fontsize=6.4, color="0.42", va="top", ha=ha,
                zorder=1)


def draw_a3(ax, rows, metric, color=A3_COLOR, ls="-", marker="o", label=None):
    line = [r for r in rows if not r["_anchor"]]
    x = np.array([fnum(r, "installed_bpp_mean") for r in line])
    y = np.array([fnum(r, metric + "_mean") for r in line])
    lo = np.array([fnum(r, metric + "_ci95_low") for r in line])
    hi = np.array([fnum(r, metric + "_ci95_high") for r in line])
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0)
    ax.fill_between(x[ok], lo[ok], hi[ok], color=color, alpha=0.15, lw=0,
                    zorder=2)
    ax.plot(x[ok], y[ok], color=color, lw=2.2, ls=ls, marker=marker, ms=4.6,
            mec="white", mew=0.6, label=label, zorder=6)
    return x[ok], y[ok]


def draw_anchor(ax, rows, metric, color=A3_COLOR, scale=1):
    anchors = [r for r in rows if r["_anchor"]]
    if not anchors:
        return None
    r = anchors[0]
    x = fnum(r, "installed_bpp_mean")
    y = scale * fnum(r, metric + "_mean")
    if not np.isfinite(x) or x <= 0:
        raise ValueError("R_text requires measured positive installed bpp")
    ax.plot([x], [y], marker="D", ms=6.0, mfc="white", mec=color,
            mew=1.6, ls="none", zorder=7)
    return (x, y)


def draw_codecs(ax, frontiers, metric, families=("vtm_yuv444", "mbt2018",
                                                 "cheng2020-anchor")):
    for fam, label, color, marker in CODEC_STYLE:
        if fam not in families:
            continue
        cells = [c for c in frontiers if c["family"] == fam
                 and c["metric"] == metric and c["coverage"] == 24]
        cells = envelope(cells, metric)
        if not cells:
            continue
        ax.plot([c["mean_bpp"] for c in cells], [c["mean"] for c in cells],
                color=color, lw=1.0, marker=marker, ms=3.1, alpha=0.9,
                label=label, zorder=3)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", type=Path, default=None)
    ap.add_argument("--frontier-settings", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=HERE)
    ap.add_argument("--stem", default="fig_ultralow_005_to_220_pareto")
    ap.add_argument("--note", default=None)
    args = ap.parse_args(argv)

    # ---- input discovery -------------------------------------------------- #
    summary_candidates = [args.summary] if args.summary else [
        HERE / "summary_12rate_full_spectrum.csv",
        HERE / "preview_archived8" / "summary_8rate_full_spectrum.csv",
        Path("/root/repo/results/A5/kodak24-pareto-8rate/table1_kodak24_8rate_main.csv"),
    ]
    summary_path = next((p for p in summary_candidates if p and p.exists()), None)
    if summary_path is None:
        raise SystemExit("no A3 summary CSV found; pass --summary")

    frontier_candidates = [args.frontier_settings] if args.frontier_settings else [
        HERE / "frontier_settings_all.csv",
        HERE / "preview_archived8" / "frontier_settings_all.csv",
        Path("/root/repo/results/A5/kodak24-pareto-8rate/benchmark_kodak24_8rate_frontiers.csv"),
    ]
    frontier_path = next((p for p in frontier_candidates if p and p.exists()), None)
    if frontier_path is None:
        print("[warn] no frontier table found; conventional codecs will be omitted",
              file=sys.stderr)
        frontiers = []
    else:
        frontiers = load_frontier_settings(frontier_path)
        if not any(f["metric"] == "dino_mix" for f in frontiers):
            frontiers = load_legacy_frontiers(frontier_path)
        cov24 = {f["family"] for f in frontiers if f["coverage"] == 24}
        print(f"[info] frontiers: {frontier_path} -> {len(frontiers)} rows; "
              f"families with 24/24 coverage: {sorted(cov24)}", file=sys.stderr)

    rows = load_summary(summary_path)
    tags = [r["tag"] for r in rows]
    missing = [t for t in TAGS_12 if t not in tags]
    print(f"[info] A3 arm: {summary_path} ({len(rows)} tags: {tags})", file=sys.stderr)

    note = args.note
    if note is None:
        if missing:
            note = ("Preview from archived A5 data: A3 arm has "
                    f"{len(tags)} rate tags (R015-R220); "
                    f"pending: {', '.join(missing)}. "
                    "Conventional-codec curves use measured setting means over 24 sources.")
        else:
            note = ("Shaded bands: 95% paired-bootstrap CI over 24 sources "
                    "(10,000 resamples, seed 20261208). Conventional-codec lines: "
                    "nondominated measured mean rates and scores over 24/24 sources.")

    # ---- figure ----------------------------------------------------------- #
    plt.rcParams.update({
        "font.size": 8.5, "font.family": "DejaVu Sans", "pdf.fonttype": 42, "pdf.compression": 0,
        "axes.titlesize": 10, "axes.labelsize": 8.5, "legend.fontsize": 7.6,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
    })
    fig, axs = plt.subplots(2, 2, figsize=(10.8, 8.0))
    fig.subplots_adjust(left=0.078, right=0.918, top=0.945, bottom=0.165,
                        hspace=0.34, wspace=0.30)
    ax_a, ax_b, ax_c, ax_d = axs.flat
    # Include every visible dataset's measured positive rate on the logarithmic axis.
    rates = [fnum(r, "installed_bpp_mean") for r in rows]
    rates += [r["mean_bpp"] for r in frontiers if r["coverage"] == 24]
    xmin = min([XLIM[0]] + [0.94*x for x in rates if np.isfinite(x) and x > 0])
    for ax in axs.flat:
        style_axes(ax, xmin)
        ax.set_xlabel("Mean installed bits per original pixel (log scale)")
    add_guides(ax_a, labels=True)
    for ax in (ax_b, ax_c, ax_d):
        add_guides(ax)

    # (a) DINOv2 spatial similarity
    ax_a.set_title("(a) Spatial content similarity  ↑", loc="left", weight="bold")
    draw_codecs(ax_a, frontiers, "dino_mix")
    draw_a3(ax_a, rows, "dino_mix", label="A3 (ours)")
    anchor_a = draw_anchor(ax_a, rows, "dino_mix")
    ax_a.set_ylabel("DINOv2-mix  (higher better)")

    # (b) LPIPS
    ax_b.set_title("(b) Perceptual distance  ↓", loc="left", weight="bold")
    draw_codecs(ax_b, frontiers, "lpips_cpu")
    draw_a3(ax_b, rows, "lpips_cpu")
    draw_anchor(ax_b, rows, "lpips_cpu")
    ax_b.set_ylabel("LPIPS  (lower better)")

    # (c) TOPIQ-NR (left) and LIQE (right)
    ax_c.set_title("(c) Technical quality  ↑", loc="left", weight="bold")
    ax_cr = ax_c.twinx()
    draw_codecs(ax_c, frontiers, "official_topiq_nr_cpu")
    draw_a3(ax_c, rows, "official_topiq_nr_cpu")
    draw_anchor(ax_c, rows, "official_topiq_nr_cpu")
    for fam, label, color, marker in CODEC_STYLE:
        cells = [c for c in frontiers if c["family"] == fam
                 and c["metric"] == "liqe_cpu" and c["coverage"] == 24]
        cells = envelope(cells, "liqe_cpu")
        if cells:
            ax_cr.plot([c["mean_bpp"] for c in cells], [c["mean"] for c in cells],
                       color=color, lw=0.9, ls="--", marker=marker, ms=2.6,
                       alpha=0.8, zorder=3)
    for met, axis in (("liqe_cpu", ax_cr),):
        line = [r for r in rows if not r["_anchor"]]
        x = np.array([fnum(r, "installed_bpp_mean") for r in line])
        y = np.array([fnum(r, met + "_mean") for r in line])
        lo = np.array([fnum(r, met + "_ci95_low") for r in line])
        hi = np.array([fnum(r, met + "_ci95_high") for r in line])
        ok = np.isfinite(x) & np.isfinite(y) & (x > 0)
        axis.fill_between(x[ok], lo[ok], hi[ok], color="#0072B2", alpha=0.12,
                          lw=0, zorder=2)
        axis.plot(x[ok], y[ok], color="#0072B2", lw=2.0, ls="--", marker="s",
                  ms=3.6, mec="white", mew=0.5, zorder=6)
        draw_anchor(axis, rows, met, color="#0072B2")
    ax_c.set_ylabel("TOPIQ-NR  (higher better)", color=A3_COLOR)
    ax_cr.set_ylabel("LIQE  (higher better)", color="#0072B2")
    ax_c.tick_params(axis="y", colors=A3_COLOR)
    ax_cr.tick_params(axis="y", colors="#0072B2")
    ax_cr.spines["right"].set_visible(True)
    ax_cr.spines["right"].set_color("#0072B2")
    ax_cr.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.text(0.015, 0.955, "solid: TOPIQ-NR (left)   dashed: LIQE (right)",
              transform=ax_c.transAxes, fontsize=6.6, color="0.35", va="top",
              bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85))

    # (d) NR-R03 target score (left) and CSD top-1 (right)
    ax_d.set_title("(d) Style alignment  ↑", loc="left", weight="bold")
    ax_dr = ax_d.twinx()
    draw_a3(ax_d, rows, "nr_r03_target_style_score")
    draw_anchor(ax_d, rows, "nr_r03_target_style_score")
    line = [r for r in rows if not r["_anchor"]]
    xd = np.array([fnum(r, "installed_bpp_mean") for r in line])
    csd = np.array([100.0 * fnum(r, "csd_top1_mean") for r in line])
    ax_dr.fill_between(xd, [100*fnum(r, "csd_top1_ci95_low") for r in line],
                       [100*fnum(r, "csd_top1_ci95_high") for r in line],
                       color="#0072B2", alpha=0.12, lw=0, zorder=2)
    draw_anchor(ax_dr, rows, "csd_top1", color="#0072B2", scale=100)
    ax_dr.plot(xd, csd, color="#0072B2", lw=1.9, ls="--", marker="x", ms=4.2,
               zorder=6)
    ax_d.set_ylabel("NR-R03 target score  (higher better)", color=A3_COLOR)
    ax_d.tick_params(axis="y", colors=A3_COLOR)
    ax_dr.set_ylabel("CSD top-1 (%)", color="#0072B2")
    ax_dr.tick_params(axis="y", colors="#0072B2")
    ax_dr.spines["right"].set_visible(True)
    ax_dr.spines["right"].set_color("#0072B2")
    ax_dr.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.text(0.015, 0.955, "solid: NR-R03 (left)   dashed: CSD top-1 (right)",
              transform=ax_d.transAxes, fontsize=6.6, color="0.35", va="top",
              bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85))

    # R_text annotation on panel (a)
    if anchor_a is not None:
        ax_a.annotate(
            f"R_text: zero content payload\n{anchor_a[0]:.5f} installed bpp",
            xy=anchor_a, xycoords="data", xytext=(0.30, 0.06),
            textcoords="axes fraction", fontsize=6.8, color="0.25",
            ha="left", va="bottom",
            arrowprops=dict(arrowstyle="-", lw=0.8, color="0.45",
                            shrinkA=2, shrinkB=3))
    else:
        ax_a.text(0.015, 0.045,
                  "R_text anchor not in this (archived) A3 subset",
                  transform=ax_a.transAxes, fontsize=6.6, color="0.55",
                  va="bottom")

    # keep bands inside the axes
    for ax in (ax_a, ax_b, ax_c, ax_d):
        ax.margins(y=0.10)
    ax_cr.margins(y=0.12)
    ax_dr.margins(y=0.12)

    # legend outside the plotting area
    handles = [Line2D([], [], color=A3_COLOR, lw=2.4, marker="o", ms=5,
                      mec="white", mew=0.6, label="A3 (ours, 95% CI band)")]
    handles += [Line2D([], [], color=color, lw=1.1, marker=marker, ms=3.4,
                       alpha=0.9, label=label)
                for _fam, label, color, marker in CODEC_STYLE]
    handles += [Line2D([], [], color="0.55", lw=0.9, ls=(0, (1, 2.2)),
                       label="budget guides")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.052),
               ncol=5, frameon=False, handlelength=2.2, columnspacing=1.8,
               fontsize=8)
    fig.text(0.5, 0.010, note, ha="center", va="bottom", fontsize=6.7,
             color="0.32")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_png = args.out_dir / f"{args.stem}.png"
    out_pdf = args.out_dir / f"{args.stem}.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[info] wrote {out_png}")
    print(f"[info] wrote {out_pdf}")
    print(f"[info] note: {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

