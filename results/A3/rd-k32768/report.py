"""Build the fixed Kodak comparison from measured streams and SHA-256-linked scores."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics as stats
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageChops

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
A3 = HERE.parent
SOURCES = ("kodim03", "kodim13", "kodim23")
STYLES = ("Pixel", "3D_Chibi", "Pop_Art", "Paper_Cutting")
TARGETS = ("R020", "R035", "R055", "R080", "R120", "R160", "R220")
NEW, PTQ, OLD = "RD K=32768", "PTQ K=32768", "RD K=8192"
CODECS = {"vtm_yuv444": ("qp37", "qp42", "qp47", "qp51"),
          "mbt2018": ("q1", "q2"), "cheng2020-anchor": ("q1", "q2")}
FR = ("psnr_db", "ssim", "lpips", "clip_i", "ms_ssim", "dists", "topiq_fr", "dinov2")
NR = ("liqe", "qualiclip", "qrealign", "topiq_nr")
METRICS = FR + NR + ("csd", "target_rank", "dreamsim")
REQUIRED = METRICS[:-1]


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(name, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (HERE / name).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, columns)
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(path):
    return path.resolve().relative_to(ROOT).as_posix()


def number(value):
    if value in ("", None):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def check_row(row, method):
    source = row["source"]
    reference = ROOT / row.get("reference", f"experiments/kodak_style_routes/full24/input/sources/{source}.png")
    image = ROOT / row["image"]
    stream = ROOT / row["stream"]
    with Image.open(reference) as original, Image.open(image) as decoded:
        if original.size != decoded.size:
            raise ValueError(f"Reference/image dimensions differ: {image}")
        width, height = original.size
    size = stream.stat().st_size
    bpp = size * 8 / (width * height)
    if not math.isclose(bpp, float(row["bpp"]), abs_tol=1e-10):
        raise ValueError(f"Stream rate mismatch: {stream}")
    for asset, field in ((image, "sha256"), (stream, "stream_sha256"), (reference, "reference_sha256")):
        actual = sha(asset)
        if row.get(field) and actual != row[field]:
            raise ValueError(f"Checksum mismatch: {asset}")
        row[field] = actual
    return dict(row, method=method, bpp=bpp, installed_bytes=size, reference=canonical(reference),
                image=canonical(image), stream=canonical(stream), width=width, height=height,
                under_024=bpp < .24)


def historical():
    for name, method, tags in (("a3-points.csv", PTQ, ("Q2", "T075", "Q3")),
                               ("phase2_rd_curve.csv", OLD, ("R030", "R050", "R100", "R160"))):
        for row in csv_rows(A3 / name):
            if row["source"] in SOURCES and row["style"] in STYLES and row["tag"] in tags:
                yield check_row(row, method)


def baseline():
    package = ROOT / "deliverables/Kodak24\u539f\u7167\u5168\u91cf\u62a5\u544a"
    index = {row["original_path"]: package / row["package_path"]
             for row in csv_rows(package / "data/asset-index.csv")}
    supplement = {(row["sha256"], row["source_sha256"]): row for row in
                  csv_rows(ROOT / "results/A2-codec-demo/baselines/fr_supplement_A.csv")}
    original_directory = ROOT / "experiments/kodak_style_routes/full24/input/sources"
    for source in SOURCES:
        relative = canonical(original_directory / f"{source}.png")
        with Image.open(ROOT / relative) as local, Image.open(index[relative]) as archived:
            if local.size != archived.size or ImageChops.difference(
                    local.convert("RGB"), archived.convert("RGB")).getbbox():
                raise ValueError(f"Track A and A3 do not share source pixels: {source}")
    for row in csv_rows(package / "report/measurements.csv"):
        codec = row["codec"]
        if (row["track"] != "A" or row["source"] not in SOURCES or
                row["setting"] not in CODECS.get(codec, ()) or float(row["bpp"]) >= .24):
            continue
        # Supplement metrics require both decoded and reference image hashes.
        extra = supplement.get((row["sha256"], row["source_sha256"]), {})
        metrics = {m: row[m] for m in NR if m in row}
        metrics.update({m: extra[m] for m in ("lpips", "dists") if m in extra})
        yield check_row(dict(source=row["source"], style="", tag=row["setting"],
                             image=canonical(index[row["decoded_path"]]),
                             stream=canonical(index[row["bitstream_path"]]),
                             reference=canonical(index[row["source_path"]]),
                             reference_sha256=row["source_sha256"], sha256=row["sha256"],
                             stream_sha256=row["bitstream_sha256"], bpp=row["bpp"],
                             psnr_db=row["psnr"], ssim=row["ssim"], **metrics), codec)


def read_rows(path):
    if not path or not path.is_file():
        return []
    if path.suffix == ".csv":
        return csv_rows(path)
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text("utf-8-sig").splitlines() if line.strip()]
    return json.loads(path.read_text("utf-8-sig"))


def identify(row):
    return tuple(row[key] for key in ("method", "tag", "source", "style", "sha256", "reference_sha256"))


def inventory(new_path):
    rows = [*historical(), *baseline()]
    for row in read_rows(new_path):
        if row["style"] not in STYLES or row["source"] not in SOURCES or row["tag"] not in TARGETS:
            raise ValueError(f"Unexpected new RD inventory row: {row}")
        if row.get("image_sha256"):
            normalized = dict(row, sha256=row["image_sha256"],
                              image=canonical(HERE / row["image"]), stream=canonical(HERE / row["stream"]))
            rows.append(check_row(normalized, NEW))
    keys = [identify(row)[:4] for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate method/tag/source/style rows")
    return rows


def merge(rows, scored_path):
    scores = {identify(row): row for row in read_rows(scored_path)}
    for row in rows:
        score = scores.get(identify(row), {})
        for key in METRICS:
            row[key] = number(score.get(key)) if number(score.get(key)) is not None else number(row.get(key))
        row["score_row_matched"] = bool(score)
        row["target_style_applicable"] = bool(row["style"])
    return rows


def groups(rows, *keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[key] for key in keys)].append(row)
    return result


def mean(values):
    values = [x for x in values if x is not None]
    return stats.mean(values) if values else None


def summary(rows):
    result = []
    grouped = groups(rows, "method", "tag")
    for tag in TARGETS:
        grouped.setdefault((NEW, tag), [])
    for (method, tag), group in sorted(grouped.items()):
        valid = [row for row in group if row["under_024"]]
        row = dict(method=method, tag=tag, n=len(valid), observed=len(group),
                   expected=3 if method in CODECS else 12, n_sources=len({r["source"] for r in valid}),
                   target_bpp=int(tag[1:]) / 1000 if method == NEW else None,
                   bpp=mean([r["bpp"] for r in valid]))
        for metric in METRICS:
            measured = [r for r in valid if r[metric] is not None]
            row[metric] = mean([r[metric] for r in measured])
            row[metric + "_n"] = len(measured)
            row[metric + "_bpp"] = mean([r["bpp"] for r in measured])
        ranks_available = [r["target_rank"] for r in valid if r["target_rank"] is not None]
        row["style_top1_rate"] = mean([int(rank == 1) for rank in ranks_available])
        result.append(row)
    return result


def ranks(values):
    result = [0.] * len(values)
    i = 0
    for _, indices in itertools.groupby(sorted(range(len(values)), key=values.__getitem__),
                                        key=values.__getitem__):
        tied = list(indices)
        rank = i + (1 + len(tied)) / 2
        for idx in tied:
            result[idx] = rank
        i += len(tied)
    return result


def spearman(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if len(pairs) < 3:
        return None, len(pairs)
    x, y = zip(*pairs)
    return (stats.correlation(ranks(x), ranks(y)) if len(set(x)) > 1 and
            len(set(y)) > 1 else None), len(pairs)


def diagnostics(rows):
    rd = [r for r in rows if r["method"] == NEW and r["under_024"]]
    controls = [r for r in rows if r["method"] in CODECS]
    metrics = FR + NR + (("dreamsim",) if any(r["dreamsim"] is not None for r in rd + controls) else ())
    correlation = []
    for scope, data in (("rd", rd), ("track_a", controls), ("rd_and_track_a", rd + controls)):
        for a in metrics:
            out = dict(scope=scope, metric=a)
            for b in metrics:
                out[b], out[b + "_n"] = spearman([r[a] for r in data], [r[b] for r in data])
            correlation.append(out)
    write_csv("metric_correlation.csv", correlation)

    trend = []
    for (method, source, style), group in groups([r for r in rows if r["under_024"]],
                                              "method", "source", "style").items():
        for metric in REQUIRED:
            pairs = [(r["bpp"], r[metric]) for r in group if r[metric] is not None]
            x, y = zip(*pairs) if pairs else ((), ())
            trend.append(dict(method=method, source=source, style=style, metric=metric, n=len(x),
                              slope_per_bpp=stats.linear_regression(x, y).slope if len(set(x)) > 1 else None,
                              spearman=spearman(x, y)[0]))
    if trend:
        write_csv("metric_monotonicity.csv", trend)

    style_rows = []
    for metric in REQUIRED:
        complete_blocks = []
        for block in groups(rd, "source", "tag").values():
            if {r["style"] for r in block if r[metric] is not None} == set(STYLES):
                complete_blocks.append(block)
        centered = defaultdict(list)
        for block in complete_blocks:
            center = stats.mean(r[metric] for r in block)
            for row in block:
                centered[row["style"]].append(row[metric] - center)
        grand_ss = sum(v * v for values in centered.values() for v in values)
        style_ss = sum(len(v) * stats.mean(v) ** 2 for v in centered.values())
        for style in STYLES:
            style_rows.append(dict(metric=metric, style=style, matched_blocks=len(complete_blocks),
                                   centered_mean=mean(centered[style]),
                                   eta_squared=style_ss / grand_ss if grand_ss else None))
    write_csv("metric_style_discrimination.csv", style_rows)


def match_ptq(rows):
    new = [r for r in rows if r["method"] == NEW]
    expected = set(itertools.product(SOURCES, STYLES, TARGETS))
    if {(r["source"], r["style"], r["tag"]) for r in new} != expected:
        return False
    by_source_tag = groups([r for r in new if r["under_024"]], "source", "tag")
    ptq = groups([r for r in rows if r["method"] == PTQ and r["under_024"]], "source", "tag")
    pairs = []
    for (source, tag), reference in sorted(ptq.items()):
        anchor_rate = stats.mean(r["bpp"] for r in reference)
        candidates = []
        for (new_source, new_tag), candidate in by_source_tag.items():
            if new_source == source and {r["style"] for r in candidate} == set(STYLES):
                new_rate = stats.mean(r["bpp"] for r in candidate)
                candidates.append((abs(new_rate - anchor_rate), new_rate, new_tag, candidate))
        if not candidates:
            raise ValueError(f"No full under-cap RD style cohort for {source}/{tag}")
        _, new_rate, new_tag, matched = min(candidates)
        by_style = {r["style"]: r for r in matched}
        for anchor in reference:
            rd = by_style[anchor["style"]]
            pair = dict(source=source, style=anchor["style"], ptq_tag=tag, rd_tag=new_tag,
                        ptq_source_bpp=anchor_rate, rd_source_bpp=new_rate,
                        ptq_bpp=anchor["bpp"], rd_bpp=rd["bpp"],
                        delta_bpp=rd["bpp"] - anchor["bpp"],
                        relative_rate_delta_pct=100 * (rd["bpp"] / anchor["bpp"] - 1),
                        ptq_image=anchor["image"], rd_image=rd["image"],
                        ptq_sha256=anchor["sha256"], rd_sha256=rd["sha256"])
            for metric in METRICS:
                left, right = anchor[metric], rd[metric]
                pair["ptq_" + metric], pair["rd_" + metric] = left, right
                pair["delta_" + metric] = right - left if left is not None and right is not None else None
            pairs.append(pair)
    write_csv("ptq_rate_matched_pairs.csv", pairs)
    return True


def plot(summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    methods = (NEW, PTQ, OLD, *CODECS)
    colors = ("#ab313d", "#9a5d11", "#6639a4", "#255eaa", "#277c6c", "#537532")
    markers = ("o", "D", "s", "^", "v", "P")
    for ax, metric in zip(axes.flat, ("liqe", "psnr_db", "lpips", "qrealign", "topiq_fr", "topiq_nr")):
        for method, color, marker in zip(methods, colors, markers):
            observed = sorted((r for r in summaries if r["method"] == method and r[metric] is not None),
                              key=lambda row: row[metric + "_bpp"])
            full = [r for r in observed if r[metric + "_n"] == r["expected"]]
            partial = [r for r in observed if r not in full]
            ax.plot([r[metric + "_bpp"] for r in full], [r[metric] for r in full],
                    color=color, marker=marker, label=method)
            for item in partial:
                ax.scatter(item[metric + "_bpp"], item[metric],
                           marker=marker, facecolors="none", edgecolors=color)
        ax.set_ylabel(metric)
        ax.grid(alpha=.25)
        ax.set_xlim(0, .24)
        if not any(r[metric] is not None for r in summaries):
            ax.text(.5, .5, "Pending scores", ha="center", transform=ax.transAxes)
    for ax in axes[-1]:
        ax.set_xlabel("Measured bpp")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, bbox_to_anchor=(.5, .94), frameon=False)
    new_count = sum(r["n"] for r in summaries if r["method"] == NEW)
    fig.suptitle(f"Kodak | rate–quality below 0.24 bpp  ·  New RD {new_count}/84 renders")
    fig.text(.065, .015, "Filled markers: complete cohorts. Open markers: partial cohorts. "
             "Track A reconstructs original photos. RD and PTQ render target styles.", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, .9))
    fig.savefig(HERE / "rate_quality_under_024.png", dpi=180)
    plt.close(fig)


def audit(rows, new_path, process_log, paired):
    rd = [r for r in rows if r["method"] == NEW]
    under = [r for r in rd if r["under_024"]]
    prepared = read_rows(new_path)
    fit_receipts = sorted((HERE / "fit").glob("*/training.json"))
    lines = [f"fit_receipts={len(fit_receipts)}/21", f"prepared_render_rows={len(prepared)}/84",
             f"ptq_rate_matched_pairs_generated={paired}"]
    for path in fit_receipts:
        data = json.loads(path.read_bytes())
        lines.append(
            "{source}/{tag}: target={target:.3f} measured={measured_bpp:.8f} "
            "selected_step={selected_step} initial_packet_sha256={initial_packet_sha256}".format(**data))
    missing = [f"{s}/{t}/{g}" for s, t, g in itertools.product(SOURCES, STYLES, TARGETS)
               if not any((r["source"], r["style"], r["tag"]) == (s, t, g) for r in under)]
    lines.extend((f"new_rd_rendered={len(rd)}/84", f"new_rd_under_024={len(under)}/84",
                  f"new_rd_under_024_streams={len({r['stream'] for r in under})}",
                  f"new_rd_under_024_zero_error={sum(number(r.get('max_abs_error')) == 0 for r in under)}/{len(under)}",
                  "new_rd_missing_under_024=" + (", ".join(missing) or "0")))
    for method in (NEW, PTQ, OLD, *CODECS):
        selected = [r for r in rows if r["method"] == method and r["under_024"]]
        lines.append(f"{method}: n={len(selected)} scored_rows={sum(r['score_row_matched'] for r in selected)}")
        for metric in REQUIRED:
            eligible = [r for r in selected if r["style"] or metric not in ("csd", "target_rank")]
            count = sum(r[metric] is None for r in eligible)
            lines.append(f"  {metric}: missing={count}/{len(eligible)} not_applicable={len(selected)-len(eligible)}")
    inventory_sha = sha(HERE / "inventory.json")
    pids = []
    for metric in NR:
        path = HERE / "scores" / f"{metric}.receipt.json"
        receipt = json.loads(path.read_bytes()) if path.is_file() else {}
        if receipt.get("inventory_sha256") == inventory_sha:
            lines.append(f"{metric} receipt: {json.dumps(receipt, ensure_ascii=True)}")
            pids.append(receipt["pid"])
        else:
            lines.append(f"{metric} receipt: no receipt for current inventory {inventory_sha}")
    lines.append(f"nr_four_distinct_pids={len(set(pids)) == len(NR)}")
    if process_log and process_log.is_file():
        lines.extend(("", "Recorded processes", process_log.read_text("utf-8-sig").rstrip()))
    elif len(set(pids)) == len(NR):
        lines.append("Independent NR worker PIDs, cache hits and inference counts are recorded in the receipts above.")
    (HERE / "verification.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    provenance = f"""# A3 high-dimensional rate–quality comparison

New RD has {len(rd)}/84 rendered records, of which {len(under)}/84 meet the strict measured rate cap. 
See verification.log for each missing source/style/tag and applicable score coverage.

- The Linux GPU, software versions and source hashes used for this run are recorded in
  runtime-evidence.json. Fit and render used the app environment and the fixed A2
  receiver with native CFG 4, 30 denoising steps and seed 42.
- Each content fit ran 80 updates. Checkpoints 40, 60 and 80 were measured using the
  complete installed frame. If the learned scale missed the target by more than 10%
  or exceeded the cap, the encoder searched nearby scales using the trained CDF.
  Selection minimizes fixed-noise velocity MSE among candidates within 10% of target.

- This run initializes 32,768 values by dequantizing the frozen A2 Q8 VUP from
  `full24_baseline/input/content/{'{source}'}.vup` on the cloud worker, corresponding to
  `experiments/kodak_style_routes/full24/input/content/{'{source}'}.vup` in the project layout.
  Per-fit training.json records the exact packet path and checksum, candidate checkpoints,
  measured rates and the velocity-loss selection. The rANS receiver validates A3R2
  against the independently stored expected reconstruction before rendering.
- `initial_rate_check.csv` reports initial-scale probes and A3R2 byte savings against A3R1.
  `packet_diagnostics.csv` reports selected fitted packets, including measured installed bytes,
  header/CDF/rANS components, nonzero coefficients, RMSE relative to the initial vector,
  and zero-error receiver checks. Both use packet-level data before image scoring.
- Reference is the corresponding Kodak photo. The target-style metrics apply to rendered styles.
- PTQ inputs come from results/A3/a3-points.csv. K=8192 RD inputs come from
  results/A3/phase2_rd_curve.csv. The original historical measurement files supply initial scores.
- The Track A inputs come from the delivered Kodak24 full report. Its three archived reference
  images match the A3 references pixel for pixel. Selection uses the listed
  codec settings and a strict per-image cap. Historical DISTS/LPIPS supplements require two matching hashes.
  Conventional codec rows have one image per source/setting and no target-style assignment.
- Stream size, SHA-256 and image dimensions are checked against the actual files. Rate uses
  complete installed stream bytes times eight divided by original pixel count.
- Summary means use eligible rows. Metric-specific sample counts, the mean rate over their
  exact samples, and expected cohort sizes
  are recorded. The plot connects complete cohorts only and shows partial cohorts with open markers.
- Spearman cells use average ranks for ties and pairwise finite scores. Cells remain blank
  with fewer than three pairs or zero rank variance. The combined matrix mixes render and
  original-reconstruction tasks, so the two task-specific matrices are also provided.
- Rate trends are calculated within each method/source/style across actual rates. Style differences
  are centered within matched RD source/tag blocks containing all four styles. The style
  effect reports the fraction of centered variation explained by the style means.
- The PTQ comparison is emitted after all 84 RD renders are present. For each source
  and each of Q2, T075 and Q3, it selects the under-cap RD setting whose measured mean
  rate across all four styles is closest to the PTQ rate, preferring the lower rate on
  ties. Every pair uses the same source and target style. Rate and metric deltas are
  RD minus PTQ. Residual budget differences remain visible in the per-pair rate
  columns and can affect the score deltas. No interpolation is used.
- Missing scores remain blank. Current-run scoring evidence is recorded separately from
  retained historical values. The offline check found no DreamSim checkpoint, so the
  optional metric is skipped.
"""
    (HERE / "provenance.md").write_text(provenance, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--new", type=Path, default=HERE / "render" / "rows.json")
    ap.add_argument("--scored", type=Path, default=HERE / "scored.csv")
    ap.add_argument("--process-log", type=Path)
    ap.add_argument("--inventory-only", action="store_true")
    args = ap.parse_args()
    rows = inventory(args.new)
    path = HERE / "inventory.json"
    payload = json.dumps(rows, ensure_ascii=False, indent=2).encode("utf-8")
    if not path.is_file() or path.read_bytes() != payload:
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(payload)
        temporary.replace(path)
    if args.inventory_only:
        return
    rows = merge(rows, args.scored)
    summaries = summary(rows)
    write_csv("points_all_metrics.csv", rows)
    write_csv("summary_by_point.csv", summaries)
    diagnostics(rows)
    paired = match_ptq(rows)
    plot(summaries)
    audit(rows, args.new, args.process_log, paired)


if __name__ == "__main__":
    main()
