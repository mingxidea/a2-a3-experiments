"""Aggregate and plot a complete Kodak24 A3R3 and codec evaluation."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STYLES = ("Vector", "Pop_Art", "LEGO", "Line", "Poly", "Origami", "Oil_Painting",
          "3D_Chibi", "Rick_Morty", "Ghibli")
SOURCES = tuple(f"kodim{i:02d}" for i in range(1, 25))
POINTS = {"R020": .020, "R055": .055, "R120": .120, "R160": .160}
FRONTIER_METRICS = ("liqe", "qrealign", "topiq_nr", "dinov2")
BENCH_METRICS = (*FRONTIER_METRICS, "lpips", "dists", "clip_i", "psnr_db", "ms_ssim", "ssim", "qualiclip")
A3_METRICS = (*BENCH_METRICS, "first_use_bpp", "csd", "target_rank", "top1_hit",
              "style_topiq_nr", "style_topiq_fr_v1", "style_topiq_fr_v2")
LOWER = {"lpips", "dists", "target_rank"}
CODECS = ("vtm_yuv444", "mbt2018", "cheng2020-anchor")
BOOTSTRAP_SEED = 20261203
BOOTSTRAP_REPLICATES = 1000


def numeric(data, fields):
    for field in fields:
        if field not in data:
            raise ValueError(f"Missing numeric column: {field}")
        data[field] = pd.to_numeric(data[field], errors="raise")
        if not np.isfinite(data[field].to_numpy()).all():
            raise ValueError(f"Missing/nonfinite {field}")


def read_a3(path, test, allow_missing_v2):
    data = pd.read_csv(path)
    data = data.rename(columns={old: new for old, new in (("bpp", "installed_bpp"),
                            ("style_topiq_fr", "style_topiq_fr_v1"))
                            if new not in data.columns and old in data.columns})
    if "top1_hit" not in data:
        data["top1_hit"] = data["target_rank"].eq(1).astype(int)
    if not data["top1_hit"].equals(data["target_rank"].eq(1).astype(data["top1_hit"].dtype)):
        raise ValueError("CSD Top-1 and target rank disagree")
    sources = tuple(sorted(data["source"].unique())) if test else SOURCES
    tags = tuple(sorted(data["tag"].unique())) if test else tuple(POINTS)
    expected = {(s, t, k) for s in sources for t in tags for k in STYLES}
    observed = set(data[["source", "tag", "style"]].itertuples(index=False, name=None))
    if len(observed) != len(data) or expected != observed:
        raise ValueError(f"Incomplete or duplicate A3 grid: n={len(data)}, expected={len(expected)}")
    if allow_missing_v2 and "style_topiq_fr_v2" in data and data["style_topiq_fr_v2"].isna().all():
        data = data.drop(columns="style_topiq_fr_v2")
    optional = {"ssim"}
    if allow_missing_v2:
        optional.add("style_topiq_fr_v2")
    required = ["installed_bpp", *[m for m in A3_METRICS if m in data or not test and m not in optional]]
    numeric(data, required)
    if not test:
        version = data.get("packet_format", data.get("container"))
        exact = data["receiver_exact"].astype(str).str.lower().isin({"1", "true"})
        if version is None or not version.eq("A3R3").all() or not exact.all() or not data["max_abs_error"].eq(0).all():
            raise ValueError("A3 rows must describe exact A3R3 receiver outputs")
        if (not data["source_pixels"].eq(393216).all()
                or not np.allclose(data["installed_bpp"], data["installed_bytes"] * 8 / 393216, rtol=0, atol=1e-12)):
            raise ValueError("A3 wire bytes or pixel denominator disagree")
        if not (data["installed_bpp"] <= data["tag"].map(POINTS) + 1e-12).all():
            raise ValueError("A3 entry exceeds its point budget")
    return data, sources, tags


def interval(values, sample):
    values = np.asarray(values, dtype=float)
    lo, hi = np.quantile(values[sample].mean(axis=1), [.025, .975])
    return float(values.mean()), float(values.std(ddof=1)), float(lo), float(hi)


def summaries(data, sources, tags, sample):
    fields = ["installed_bpp", *[m for m in A3_METRICS if m in data]]
    summaries, styles = [], []
    for tag in tags:
        rows = data[data["tag"].eq(tag)]
        point = dict(tag=tag, sources=len(sources), styles_per_source=len(STYLES),
                     images=len(rows), bootstrap_replicates=BOOTSTRAP_REPLICATES, bootstrap_seed=BOOTSTRAP_SEED)
        source_means = rows.groupby("source")[fields].mean().reindex(sources)
        for metric in fields:
            stats = interval(source_means[metric], sample)
            point.update({f"{metric}_{label}": value for label, value in zip(("mean", "std", "ci_low", "ci_high"), stats)})
        summaries.append(point)
        for style in STYLES:
            group = rows[rows["style"].eq(style)].set_index("source").reindex(sources)
            record = dict(style=style, tag=tag, sources=len(sources), images=len(group))
            for metric in fields:
                stats = interval(group[metric], sample)
                record.update({f"{metric}_{label}": value for label, value in zip(("mean", "std", "ci_low", "ci_high"), stats)})
            styles.append(record)
    for style in STYLES:
        group = data[data["style"].eq(style)].groupby("source")[fields].mean().reindex(sources)
        record = dict(style=style, tag="all", sources=len(sources), images=len(sources) * len(tags))
        for metric in fields:
            stats = interval(group[metric], sample)
            record.update({f"{metric}_{label}": value for label, value in zip(("mean", "std", "ci_low", "ci_high"), stats)})
        styles.append(record)
    return pd.DataFrame(summaries), pd.DataFrame(styles)


def join_heads(data, file):
    if file is None:
        return data
    long = pd.read_csv(file)
    heads = long.pivot(index=["source", "tag", "style"], columns="head_style",
                       values=["style_topiq_nr", "style_topiq_fr_v2"])
    heads.columns = [f"{score}__{head}" for score, head in heads.columns]
    return data.merge(heads.reset_index(), validate="one_to_one", how="left", on=["source", "tag", "style"])


def selectivity(data, sources, tags, test, allow_missing_v2):
    output = []
    for metric in ("style_topiq_nr", "style_topiq_fr_v2"):
        fields = [f"{metric}__{s}" for s in STYLES]
        if (test or allow_missing_v2 and metric == "style_topiq_fr_v2") and not set(fields).issubset(data):
            continue
        numeric(data, fields)
        for style, column in zip(STYLES, fields):
            if metric in data and not np.allclose(data.loc[data["style"].eq(style), column],
                                                  data.loc[data["style"].eq(style), metric], rtol=0, atol=1e-8):
                raise ValueError(f"Matched head disagreement for {metric}: {style}")
            for tag in ("all", *tags):
                subset = data if tag == "all" else data[data["tag"].eq(tag)]
                choices = subset.pivot(index=["source", "tag"], columns="style", values=column)
                alternatives = choices.drop(columns=style)
                differences = choices[style].to_numpy()[:, None] - alternatives.to_numpy()
                wins = int((differences > 0).sum())
                ties = int((differences == 0).sum())
                losses = int((differences < 0).sum())
                count = len(sources) * (len(tags) if tag == "all" else 1) * (len(STYLES)-1)
                if differences.size != count:
                    raise ValueError(f"Unbalanced style selection for {metric}: {style} {tag}")
                output.append(dict(metric=metric, style=style, tag=tag, sources=len(sources),
                                   pairs=count, wins=wins, ties=ties, losses=losses, win_rate=wins/count,
                                   win_rate_half_ties=(wins + .5 * ties)/count, mean_margin=float(differences.mean())))
    return pd.DataFrame(output, columns=("metric", "style", "tag", "sources", "pairs", "wins", "ties",
                                         "losses", "win_rate", "win_rate_half_ties", "mean_margin"))


def monotonicity(data, sample):
    records = []
    for metric in ("style_topiq_nr", "style_topiq_fr_v1", "style_topiq_fr_v2"):
        if metric not in data:
            continue
        for style in ("all", *STYLES):
            view = data if style == "all" else data[data["style"].eq(style)]
            averages = view.groupby(["source", "tag"], as_index=False)[[metric, "installed_bpp"]].mean()
            values, adjacent, constants = [], [], 0
            for _, group in averages.groupby("source", sort=True):
                ordered = group.sort_values("installed_bpp")
                change = np.diff(ordered[metric])
                rate = ordered["installed_bpp"].rank()
                score = ordered[metric].rank()
                if score.nunique() <= 1 or rate.nunique() <= 1:
                    constants += 1
                    values.append(0.)
                else:
                    values.append(float(rate.corr(score)))
                adjacent.extend(change)
            mean, std, lo, hi = interval(values, sample)
            records.append(dict(metric=metric, style=style, sources=len(values), source_mean_srcc=mean,
                                source_std_srcc=std, ci_low=lo, ci_high=hi, undefined_srcc_as_zero=constants,
                                adjacent_pairs=len(adjacent), nondecreasing_fraction=float((np.asarray(adjacent)>=0).mean()),
                                mean_adjacent_delta=float(np.mean(adjacent))))
    return pd.DataFrame(records)


def read_baselines(paths, test):
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        if "source" not in frame and "rel_id" in frame:
            frame = frame.rename(columns={"rel_id": "source"})
        if "bpp" not in frame and "installed_bpp" in frame:
            frame = frame.rename(columns={"installed_bpp": "bpp"})
        frame["variant"] = frame.get("variant", np.where(frame["codec"].str.endswith("_resampled"),
                                                        "resampled", "native"))
        frame["variant"] = frame["variant"].fillna("native").replace(
            {"original": "native", "Track A": "native", "full": "native", "native_resolution": "native"})
        frame["codec"] = frame["codec"].str.removesuffix("_resampled").replace(
            {"cheng2020_anchor": "cheng2020-anchor", "VTM": "vtm_yuv444"})
        frame["setting"] = frame["setting"].astype(str)
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    if not set(data["variant"]).issubset({"native", "resampled"}):
        raise ValueError(f"Unknown baseline variant: {set(data['variant'])}")
    if not test and not set(CODECS).issubset(set(data["codec"])):
        raise ValueError("Missing conventional codec")
    data = data[data["codec"].isin(CODECS)].copy()
    numeric(data, ["bpp"])
    for metric in BENCH_METRICS:
        if metric in data:
            data[metric] = pd.to_numeric(data[metric], errors="raise")
    keys = ["source", "codec", "variant", "setting"]
    if data.duplicated(keys).any():
        raise ValueError("Duplicate baseline source/codec/variant/setting")
    return data


def frontier(rows, metric):
    direction = -1 if metric in LOWER else 1
    best = -np.inf
    result = []
    for row in sorted(rows, key=lambda r: (r["bpp"], -direction*r["value"], r["setting"])):
        transformed = row["value"] * direction
        if transformed > best:
            result.append(row)
            best = transformed
    return result


def benchmarks(a3, baseline, sources, tags, sample, test):
    records = []
    conventional = baseline[baseline["source"].isin(sources)]
    complete = set(sources)
    for metric in BENCH_METRICS:
        if metric not in baseline or metric not in a3:
            if not test and metric in FRONTIER_METRICS:
                raise ValueError(f"Missing shared frontier metric: {metric}")
            continue
        eligible = []
        for (codec, variant, setting), group in conventional.groupby(["codec", "variant", "setting"]):
            if (set(group["source"]) != complete or group["bpp"].max() >= .24
                    or not np.isfinite(group[metric]).all()):
                continue
            aligned = group.set_index("source").reindex(sources)
            value, sd, lo, hi = interval(aligned[metric], sample)
            eligible.append(dict(codec=codec, variant=variant, setting=setting, bpp=aligned["bpp"].mean(),
                                 worst_source_bpp=aligned["bpp"].max(), value=value, std=sd, ci_low=lo,
                                 ci_high=hi, sources=len(sources)))
        a3_rows = []
        for tag in tags:
            means = a3[a3["tag"].eq(tag)].groupby("source")[["installed_bpp", metric]].mean().reindex(sources)
            value, sd, lo, hi = interval(means[metric], sample)
            a3_rows.append(dict(codec="A3R3 New10", variant="a3r3", setting=tag, bpp=means["installed_bpp"].mean(),
                                worst_source_bpp=means["installed_bpp"].max(), value=value, std=sd, ci_low=lo,
                                ci_high=hi, sources=len(sources)))
        for codec in ("A3R3 New10", *CODECS):
            variants = ("a3r3",) if codec == "A3R3 New10" else ("native", "resampled", "combined")
            for view in variants:
                candidates = a3_rows if view == "a3r3" else [
                    x for x in eligible if x["codec"] == codec and (view == "combined" or x["variant"] == view)]
                envelope = a3_rows if view == "a3r3" else frontier(candidates, metric)
                records.extend(dict(x, metric=metric, view=view, row_type="frontier", status="ok") for x in envelope)
                if view not in ("a3r3", "combined"):
                    continue
                for tag, budget in POINTS.items():
                    feasible = [x for x in candidates if x["worst_source_bpp"] <= budget + 1e-12]
                    direction = -1 if metric in LOWER else 1
                    best = max(feasible, key=lambda x: (direction*x["value"], -x["bpp"])) if feasible else None
                    base = best or dict(codec=codec, variant="", setting="", sources=len(sources))
                    records.append(dict(base, metric=metric, view=view, row_type="budget",
                                        budget_tag=tag, budget_bpp=budget,
                                        status="ok" if best else "no_common_setting_within_cap"))
    return pd.DataFrame(records)


def plot(output, point, styles, compare, selection, test):
    prefix = "Smoke test · " if test else ""
    labels = {"liqe": "LIQE", "qrealign": "Q-ReAlign", "topiq_nr": "Frozen TOPIQ-NR", "dinov2": "DINOv2"}
    colors = {"A3R3 New10": "#b14128", "vtm_yuv444": "#1b74a5", "mbt2018": "#198468",
              "cheng2020-anchor": "#703f9e"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, metric in zip(axes.flat, FRONTIER_METRICS):
        for codec, color in colors.items():
            view = "a3r3" if codec == "A3R3 New10" else "combined"
            series = compare[(compare["metric"].eq(metric)) & (compare["row_type"].eq("frontier"))
                             & (compare["view"].eq(view)) & (compare["codec"].eq(codec))].sort_values("bpp")
            if series.empty:
                continue
            x, y = series["bpp"].to_numpy(float), series["value"].to_numpy(float)
            lo, hi = series["ci_low"].to_numpy(float), series["ci_high"].to_numpy(float)
            ax.plot(x, y, marker="o", color=color, label=codec)
            ax.fill_between(x, lo, hi, color=color, alpha=.14)
        ax.set_title(labels[metric])
        ax.set_xlabel("Installed bpp per source pixel")
        ax.grid(alpha=.18)
    if axes[0, 0].lines:
        axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"{prefix}Rate–quality across {int(point.iloc[0]['sources'])} Kodak sources")
    fig.savefig(output / "rate_quality_kodak24_under_024.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 5, figsize=(15, 6), layout="constrained", sharex=True)
    lines = [("style_topiq_nr", "NR", "#198468"), ("style_topiq_fr_v1", "FR v1", "#1b74a5"),
             ("style_topiq_fr_v2", "FR v2", "#b14128")]
    for ax, style in zip(axes.flat, STYLES):
        rows = styles[(styles["style"].eq(style)) & ~styles["tag"].eq("all")].sort_values("installed_bpp_mean")
        x = rows["installed_bpp_mean"].to_numpy(float)
        for metric, label, color in lines:
            if f"{metric}_mean" not in rows:
                continue
            ax.plot(x, rows[f"{metric}_mean"], marker="o", label=label, color=color)
            ax.fill_between(x, rows[f"{metric}_ci_low"].to_numpy(float), rows[f"{metric}_ci_high"].to_numpy(float),
                            color=color, alpha=.12)
        ax.set_title(style.replace("_", " "))
        ax.grid(alpha=.18)
    if axes[0, 0].lines:
        axes[0, 0].legend(fontsize=8)
    fig.supxlabel("Installed bpp per source pixel")
    model_note = ""
    if "style_topiq_fr_v2_mean" not in styles and not test:
        model_note = "\nFR v2 withheld after sealed evaluation"
    fig.suptitle(prefix + "Style-TOPIQ by style and rate" + model_note)
    fig.savefig(output / "style_topiq_v1_vs_v2_kodak24.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    aggregate = styles[styles["tag"].eq("all")].set_index("style").reindex(STYLES)
    ticks = np.arange(len(STYLES))
    for ax, metric, title, color in zip(axes.flat[:3],
        ("top1_hit", "style_topiq_nr", "style_topiq_fr_v2"),
        ("CSD Top-1", "Style-TOPIQ-NR", "Style-TOPIQ-FR v2"), ("#274766", "#198468", "#b14128")):
        if f"{metric}_mean" in aggregate:
            ax.barh(ticks, aggregate[f"{metric}_mean"], color=color)
            ax.hlines(ticks, aggregate[f"{metric}_ci_low"], aggregate[f"{metric}_ci_high"], color="black", lw=1)
        else:
            reason = "Sealed evaluation below release thresholds" if metric == "style_topiq_fr_v2" and not test else "Unavailable"
            ax.text(.5, .5, reason, transform=ax.transAxes, ha="center", va="center", fontsize=9)
        ax.set_title(title)
        ax.set_yticks(ticks, [s.replace("_", " ") for s in STYLES])
        ax.invert_yaxis()
    ax = axes.flat[3]
    for i, (metric, label, color) in enumerate((("style_topiq_nr", "NR", "#198468"),
                                                ("style_topiq_fr_v2", "FR v2", "#b14128"))):
        rows = selection[(selection["metric"].eq(metric)) & (selection["tag"].eq("all"))]
        if not rows.empty:
            values = rows.set_index("style").reindex(STYLES)["win_rate"]
            ax.barh(ticks + (i-.5)*.34, values, height=.34, color=color, label=label)
    if ax.patches:
        ax.legend(fontsize=8)
    else:
        ax.text(.5, .5, "Unavailable", transform=ax.transAxes, ha="center", va="center")
    ax.set_title("Same-head pairwise win rate")
    ax.set_yticks(ticks, [s.replace("_", " ") for s in STYLES])
    ax.invert_yaxis()
    fig.suptitle(prefix + "New ten styles across the operating points")
    fig.savefig(output / "per_style_kodak24_summary.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=Path, default=HERE / "a3_kodak24_points.csv")
    parser.add_argument("--baseline", type=Path, action="append", required=True)
    parser.add_argument("--head-scores", type=Path)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--smoke", action="store_true", help="Accept old three-source data in a separate directory")
    parser.add_argument("--allow-missing-v2", action="store_true",
                        help="Report remaining metrics if the FR v2 deployment gate blocks scoring")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.smoke and output == HERE:
        parser.error("Smoke test requires an explicit separate output directory")

    data, sources, tags = read_a3(args.points, args.smoke, args.allow_missing_v2)
    baseline = read_baselines(args.baseline, args.smoke)
    data = join_heads(data, args.head_scores)
    if args.allow_missing_v2:
        data = data.drop(columns=[x for x in data if x.startswith("style_topiq_fr_v2") and data[x].isna().all()])
    sample = np.random.default_rng(BOOTSTRAP_SEED).integers(len(sources), size=(BOOTSTRAP_REPLICATES, len(sources)))
    point, styles = summaries(data, sources, tags, sample)
    selection = selectivity(data, sources, tags, args.smoke, args.allow_missing_v2)
    monotone = monotonicity(data, sample)
    if not selection.empty:
        selected = selection.pivot(index=["style", "tag"], columns="metric",
                                   values=["pairs", "win_rate", "win_rate_half_ties"])
        selected.columns = [f"{metric}_selectivity_{name}" for name, metric in selected.columns]
        styles = styles.merge(selected.reset_index(), how="left", validate="one_to_one", on=["style", "tag"])
    if not monotone.empty:
        trends = monotone[monotone["style"].isin(STYLES)].pivot(
            index="style", columns="metric", values=["source_mean_srcc", "nondecreasing_fraction"])
        trends.columns = [f"{metric}_rate_{name}" for name, metric in trends.columns]
        trends["tag"] = "all"
        styles = styles.merge(trends.reset_index(), how="left", validate="one_to_one", on=["style", "tag"])
    benchmark = benchmarks(data, baseline, sources, tags, sample, args.smoke)
    for dest, frame in (("a3_kodak24_summary_by_point.csv", point),
                        ("a3_kodak24_by_style.csv", styles),
                        ("style_selectivity_kodak24.csv", selection),
                        ("style_monotonicity_kodak24.csv", monotone),
                        ("benchmark_kodak24_frontiers.csv", benchmark)):
        output.mkdir(parents=True, exist_ok=True)
        pending = output / (dest + ".tmp")
        frame.to_csv(pending, index=False)
        pending.replace(output / dest)
    plot(output, point, styles, benchmark, selection, args.smoke)
    (output / "summary-method.md").write_text(
        f"# {'Smoke test · ' if args.smoke else ''}Kodak aggregate protocol\n\n"
        f"Active A3 source count {len(sources)}, image count {len(data)}. FR v2 available "
        f"{'yes' if 'style_topiq_fr_v2' in data else 'no'}.\n\n"
        f"Aggregate ten styles within each source first, then give each source equal weight. "
        f"SD is sample SD across sources. The percentile 95% CI uses {BOOTSTRAP_REPLICATES} "
        f"source bootstrap draws, seed {BOOTSTRAP_SEED}. The same draws are reused for each metric and point.\n\n"
        "The conventional frontier considers settings present for every source with every stream strictly below "
        "0.24 bpp. Budget slices require the chosen single fallback setting to meet the cap for every source. "
        "If no shared setting is feasible, the CSV marks that explicitly. Lower LPIPS and DISTS are preferred. "
        "The A3 curve retains all nominal operating points.\n\n"
        "For selectivity, a target-style candidate is compared with the nine other same-source same-rate "
        "candidates on the same target style head. Strict wins and half-tie wins are recorded separately. "
        "Per-source monotonicity ranks measured rates and point scores. Constant-score source series enter "
        "the source mean as zero and their count is shown separately.\n", encoding="utf-8")
    print(f"{len(data)} A3 images / {len(sources)} sources; {len(selection)} selectivity rows; "
          f"{len(benchmark)} frontier and budget rows")


if __name__ == "__main__":
    main()
