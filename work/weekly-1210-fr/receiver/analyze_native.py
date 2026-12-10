"""Validate and score the paired native A2 content-only diagnostic."""
import argparse
import csv
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
from statistics import fmean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

SOURCES = ("kodim01", "kodim03", "kodim13", "kodim23")
RATES = ("R015", "R035", "R080", "R220")
MODES = ("historical", "both", "content_only")
LABELS = {
    "historical": "Historical oil painting",
    "both": "Caption + content + style adapters",
    "content_only": "Caption + content adapter",
    "text_both": "Style prompt + content + style adapters",
    "text_content_only": "Style prompt + content adapter",
}
METRICS = ("psnr_db", "ssim")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_rate_rows(path):
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file))
    return json.loads(path.read_bytes())


def image_path(root, source, rate, mode):
    if mode.startswith("text_"):
        return image_path(root / "text-control", source, rate, mode.removeprefix("text_"))
    key = f"{source}-{rate}"
    if mode == "content_only":
        return root / "controls" / key / "Oil_Painting" / "content_only.png"
    if mode == "historical":
        return root / "historical" / key / "Oil_Painting.png"
    return root / key / "Oil_Painting.png"


def measure(path, reference):
    with Image.open(path) as image, Image.open(reference) as original:
        target = np.asarray(image.convert("RGB"))
        ref = ImageOps.exif_transpose(original).convert("RGB")
        resized = ref.size != image.size
        if resized:
            ref = ref.resize(image.size, Image.Resampling.BICUBIC)
        baseline = np.asarray(ref, dtype=np.float64)
    target = target.astype(np.float64)
    # The archived Gaussian SSIM uses a valid 11x11 crop and population moments.
    weights = np.exp(-0.5 * (np.arange(-5, 6) / 1.5) ** 2)
    weights /= weights.sum()

    def blur(matrix):
        height, width = matrix.shape[:2]
        across = sum(weight * matrix[:, offset:width - 10 + offset]
                     for offset, weight in enumerate(weights))
        return sum(weight * across[offset:height - 10 + offset]
                   for offset, weight in enumerate(weights))

    ma, mb = blur(target), blur(baseline)
    va, vb = blur(target**2) - ma**2, blur(baseline**2) - mb**2
    cov = blur(target * baseline) - ma * mb
    c1, c2 = (0.01 * 255)**2, (0.03 * 255)**2
    ssim = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma**2 + mb**2 + c1) * (va + vb + c2))
    mse = np.square(target - baseline).mean()
    return {
        "psnr_db": 10 * math.log10(255**2 / mse) if mse else math.inf,
        "ssim": float(ssim.mean()),
        "width": target.shape[1],
        "height": target.shape[0],
        "reference_resized": resized,
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rate_metadata(row):
    bpp = float(row.get("installed_bpp") or row.get("bpp"))
    byte_count = int(row.get("installed_bytes") or round(bpp * 393216 / 8))
    require(abs(bpp - byte_count * 8 / 393216) < 1.e-8, f"bpp mismatch: {row}")
    first_bpp = row.get("first_use_bpp")
    first_bytes = row.get("first_use_bytes")
    if first_bytes:
        derived = int(first_bytes) * 8 / 393216
        require(not first_bpp or abs(float(first_bpp) - derived) < 1.e-8,
                f"First-use bpp mismatch: {row}")
        first_bpp = derived
    return byte_count, bpp, first_bpp or ""


def run(args):
    modes = (*MODES, "text_both", "text_content_only") if args.text_control else MODES
    all_rates = [row for path in args.rates for row in read_rate_rows(path)]
    rates = {}
    for row in all_rates:
        key = (row["source"], row["tag"])
        if row["style"] != "Oil_Painting" or key[0] not in SOURCES or key[1] not in RATES:
            continue
        require(key not in rates, f"Duplicate rate row {key}")
        rates[key] = row
    reference_pins = json.loads(args.references.read_bytes()) if args.references else {}
    archive = {}
    if args.archive:
        archive = {(row["source"], row["tag"]): row for row in read_rate_rows(args.archive)
                   if row["style"] == "Oil_Painting"}
    image_rows = []
    paired = []
    for source, rate in product(SOURCES, RATES):
        rate_row = rates[source, rate]
        archive_row = archive[source, rate] if args.archive else {}
        key = f"{source}-{rate}"
        reference = args.data / "references" / f"{source}.png"
        reference_hash = digest(reference)
        expected_reference = reference_pins.get(source) or rate_row.get("reference_sha256")
        if isinstance(expected_reference, dict):
            expected_reference = expected_reference["png"]
        require(expected_reference and reference_hash == expected_reference,
                f"Reference hash mismatch: {source}")
        byte_count, bpp, first_bpp = rate_metadata(rate_row)
        if archive_row:
            require(archive_row["reference_sha256"] == reference_hash, f"Archived reference mismatch: {key}")
            require(abs(float(archive_row["installed_bpp"]) - bpp) < 1.e-8,
                    f"Archived bpp mismatch: {key}")
        receipts, points = {}, {}
        for mode in modes:
            path = image_path(args.data, source, rate, mode)
            receipt_path = path.with_suffix(".json")
            receipt = json.loads(receipt_path.read_bytes())
            receipts[mode] = receipt
            image_hash = digest(path)
            require(receipt["output_sha256"] == image_hash, f"Render hash mismatch: {path}")
            require(receipt["source_id"] == key and receipt["style_id"] == "Oil_Painting",
                    f"Render identity mismatch: {path}")
            require(receipt["caption"] == rate_row["caption"], f"Prepared caption mismatch: {path}")
            require(receipt["style_sha256"] == rate_row["style_sha256"], f"Prepared style mismatch: {path}")
            if mode == "historical" and archive_row:
                require(archive_row["image_sha256"] == image_hash, f"Archive image hash mismatch: {path}")
            if mode != "historical":
                arm = mode.removeprefix("text_")
                require(receipt["arm"] == arm and
                        (receipt["positive_prompt"] != receipt["caption"]) == mode.startswith("text_"),
                        f"Unexpected prompt or arm: {path}")
                gain = float(receipt["style_gain"])
                require((gain > 0) if arm == "both" else (gain == 0),
                        f"Unexpected style gain: {path}")
            points[mode] = measure(path, reference)
            image_rows.append(dict(source=source, tag=rate, mode=mode, installed_bytes=byte_count,
                                   installed_bpp=bpp, first_use_bpp=first_bpp, **points[mode],
                                   image_sha256=image_hash, receipt_sha256=digest(receipt_path),
                                   reference_sha256=reference_hash,
                                   reference_pin_verified=bool(expected_reference),
                                   content_sha256=receipt.get("content_sha256", ""),
                                   style_sha256=receipt.get("style_sha256", "")))
        both, content, historical = (receipts[key] for key in ("both", "content_only", "historical"))
        pair_fields = ("content_sha256", "style_sha256", "caption", "negative_prompt",
                      "seed", "denoise_steps", "content_gain", "sampler", "sigma", "cfg", "native_cfg",
                      "width", "height", "runtime", "code_sha256", "anchor_sha256")
        for field in (*pair_fields, "positive_prompt"):
            require(both[field] == content[field], f"Unpaired controls for {source}-{rate}: {field}")
        for field in ("content_sha256", "style_sha256", "seed", "denoise_steps", "content_gain",
                      "sampler", "sigma", "cfg", "native_cfg", "width", "height"):
            require(both[field] == historical[field], f"Historical input mismatch for {source}-{rate}: {field}")
        if args.text_control:
            text_both = receipts["text_both"]
            text_content = receipts["text_content_only"]
            for field in pair_fields:
                require(both[field] == text_both[field] == text_content[field],
                        f"Unpaired factorial cells for {source}-{rate}: {field}")
            require(text_both["style_gain"] == both["style_gain"] and
                    text_both["positive_prompt"] == text_content["positive_prompt"] == historical["positive_prompt"],
                    f"Unpaired style prompt or style gain for {source}-{rate}")
        pair = dict(source=source, tag=rate, installed_bpp=bpp)
        for metric in METRICS:
            pair.update({f"{metric}_{mode}": points[mode][metric] for mode in modes})
            pair[f"{metric}_content_only_minus_both"] = points["content_only"][metric] - points["both"][metric]
            pair[f"{metric}_both_minus_historical"] = points["both"][metric] - points["historical"][metric]
            if args.text_control:
                values = {mode: points[mode][metric] for mode in modes}
                pair[f"{metric}_style_adapter_effect_caption"] = values["both"] - values["content_only"]
                pair[f"{metric}_style_adapter_effect_text"] = values["text_both"] - values["text_content_only"]
                pair[f"{metric}_style_text_effect_without_adapter"] = values["text_content_only"] - values["content_only"]
                pair[f"{metric}_style_text_effect_with_adapter"] = values["text_both"] - values["both"]
                pair[f"{metric}_interaction"] = (
                    pair[f"{metric}_style_adapter_effect_text"] - pair[f"{metric}_style_adapter_effect_caption"]
                )
                pair[f"{metric}_text_both_minus_historical"] = values["text_both"] - values["historical"]
        paired.append(pair)
    endpoints = []
    for source in SOURCES:
        low, high = (next(row for row in paired if row["source"] == source and row["tag"] == tag)
                     for tag in ("R015", "R220"))
        interval = high["installed_bpp"] - low["installed_bpp"]
        for metric in METRICS:
            slopes = {mode: high[f"{metric}_{mode}"] - low[f"{metric}_{mode}"] for mode in modes}
            endpoints.append(dict(source=source, metric=metric, R015_bpp=low["installed_bpp"],
                                  R220_bpp=high["installed_bpp"], **{f"gain_{k}": v for k, v in slopes.items()},
                                  **{f"gain_per_0_1_bpp_{k}": v / interval * 0.1 for k, v in slopes.items()},
                                  gain_content_only_minus_both=slopes["content_only"] - slopes["both"],
                                  gain_both_minus_historical=slopes["both"] - slopes["historical"],
                                  **({"gain_interaction": high[f"{metric}_interaction"] -
                                      low[f"{metric}_interaction"]} if args.text_control else {})))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "per_image.csv", image_rows)
    write_csv(args.out / "paired_by_source_rate.csv", paired)
    write_csv(args.out / "endpoint_slopes.csv", endpoints)
    summary = []
    for metric in METRICS:
        rows = [row for row in endpoints if row["metric"] == metric]
        fields = [field for field in rows[0] if field.startswith("gain_")]
        summary.append(dict(metric=metric, sources=len(rows), **{field: fmean(r[field] for r in rows)
                                                                  for field in fields}))
    write_csv(args.out / "endpoint_summary.csv", summary)
    plot(args.out, paired, modes)
    lines = ["# 原生接收器风格干预", "",
             f"共 {len(SOURCES)} 个源、{len(RATES)} 个码率和 {len(modes)} 个条件，均使用油画风格码流。"
             "同一源和档位沿用相同的传输字节数。关闭适配器是接收端干预。", "",
             "|指标|条件|R015→R220 平均增益|每 0.1 installed bpp 平均增益|",
             "|---|---|---:|---:|"]
    for row in summary:
        for mode in modes:
            lines.append(f"|{row['metric']}|{LABELS[mode]}|{row[f'gain_{mode}']:+.6f}|"
                         f"{row[f'gain_per_0_1_bpp_{mode}']:+.6f}|")
    lines += ["", "四个源先各自计算端点差和按实测码率归一化的斜率，再对源等权平均。"
                   "逐源逐档差值和完整 SHA-256 记录见配套 CSV。"]
    if args.text_control:
        lines += ["", "同一轮重跑的四格用于计算交互项。交互项等于带风格文字时启用适配器的效应，"
                       "减去仅用 caption 时启用适配器的效应。"]
        for row in summary:
            lines.append(f"- {row['metric']} 的平均交互项从 R015 至 R220 变化 {row['gain_interaction']:+.6f}。")
        replay_matches = sum(
            any(r["source"] == replay["source"] and r["tag"] == replay["tag"] and
                r["mode"] == "historical" and r["image_sha256"] == replay["image_sha256"] for r in image_rows)
            for replay in image_rows if replay["mode"] == "text_both"
        )
        lines.append(f"- 同轮带风格文字和适配器的重跑有 {replay_matches}/16 张与历史 PNG 字节一致。")
    (args.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot(out, paired, modes):
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.7), layout="constrained", sharex=True, sharey="row")
    historical_replay = "text_both" in modes and all(
        row[f"{metric}_text_both"] == row[f"{metric}_historical"] for row in paired for metric in METRICS
    )
    for column, source in enumerate(SOURCES):
        cells = [row for row in paired if row["source"] == source]
        x = [row["installed_bpp"] for row in cells]
        axes[0, column].set_title(source)
        for index, metric in enumerate(METRICS):
            axis = axes[index, column]
            for mode, color, marker in zip(modes, ("#626b77", "#007a78", "#c14c20", "#3157a2", "#85407c"),
                                           ("o", "s", "^", "D", "v")):
                if historical_replay and mode == "historical":
                    continue
                label = "Style prompt + both adapters (historical replay)" if historical_replay and mode == "text_both" else LABELS[mode]
                axis.plot(x, [row[f"{metric}_{mode}"] for row in cells], label=label,
                          color=color, marker=marker, linewidth=1.7, markersize=4)
            axis.grid(axis="y", alpha=0.22)
            axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("PSNR (dB)")
    axes[1, 0].set_ylabel("SSIM")
    for axis in axes[1]:
        axis.set_xlabel("Installed bpp")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=3,
               frameon=False, fontsize=9)
    fig.savefig(out / "rate_distortion.png", dpi=180)
    fig.savefig(out / "rate_distortion.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("work/weekly-1210-fr/download/native-control"))
    parser.add_argument("--out", type=Path, default=Path("results/weekly-1210-fr/native"))
    parser.add_argument("--rates", type=Path, nargs="+", required=True, help="Prepared packet manifests")
    parser.add_argument("--references", type=Path, help="Optional JSON of original reference image SHA-256 pins")
    parser.add_argument("--archive", type=Path, help="Frozen archival table for independent hash and bpp checks")
    parser.add_argument("--text-control", action="store_true", help="Include the two text-control arms")
    run(parser.parse_args())
