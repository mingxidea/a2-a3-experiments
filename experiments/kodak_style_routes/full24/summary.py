"""Build the final Chinese tuning brief and representative image sheet from completed selections."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
PILOT = {"kodim03", "kodim13", "kodim23"}
METRICS = ("csd", "ssim", "structure", "top1")
REASONS = {
    "style_gain_within_structure_limits": "风格改善并满足结构门槛",
    "structure_recovery_within_style_limit": "结构改善并满足风格门槛",
    "adaptive_thresholds_unmet": "保留固定参数",
}
SETTINGS = {"sigma": "加噪强度", "cfg": "CFG", "style_gain": "风格增益",
            "content_gain": "内容增益", "denoise_steps": "去噪步数"}


def load_json(path):
    return json.loads(path.read_bytes())


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def metric(row, arm, key):
    value = row[f"{arm}_{key}"]
    if value.lower() == "true":
        return 1
    if value.lower() == "false":
        return 0
    return float(value)


def table(group, title):
    reasons = Counter(row["reason"] for row in group)
    tuned = [row for row in group if row["selected"] == "adaptive"]
    lines = [f"### {title}", "",
             f"共 {len(group)} 组。{reasons['style_gain_within_structure_limits']} 组因风格改善采用调参，"
             f"{reasons['structure_recovery_within_style_limit']} 组因结构改善采用调参，"
             f"{reasons['adaptive_thresholds_unmet']} 组保留固定参数。"
             f"采用调参的组合覆盖 {len({r['source'] for r in tuned})} 张原图、"
             f"{len({r['style'] for r in tuned})} 种风格。", "",
             "| 输出 | 目标风格 CSD | 源图 RGB SSIM | 粗尺度灰度 SSIM | 目标 Top-1 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for arm, label in (("baseline", "固定参数"), ("adaptive", "逐图调参候选"), ("selected", "发布结果")):
        scores = [mean(metric(row, row["selected"] if arm == "selected" else arm, key) for row in group)
                  for key in METRICS]
        lines.append(f"| {label} | " + " | ".join([*(f"{v:.4f}" for v in scores[:3]), f"{scores[3]:.1%}"]) + " |")
    return lines + [""]


def featured(rows):
    cases = []
    used = set()
    for reason, factor in (("style_gain_within_structure_limits", "csd"),
                           ("structure_recovery_within_style_limit", "ssim"),
                           ("adaptive_thresholds_unmet", "csd")):
        pool = [row for row in rows if row["source"] not in PILOT and row["source"] not in used
                and row["reason"] == reason]
        if pool:
            pick = max(pool, key=lambda row: metric(row, "adaptive", factor) - metric(row, "baseline", factor))
            cases.append(pick)
            used.add(pick["source"])
    return cases


def draw_sheet(path, cases, source_index, style_index, inputs, report):
    titles = ("Kodak original", "COCO style reference", "Fixed settings", "Adaptive settings")
    width, height, gap, margin = 343, 236, 16, 24
    page_w = margin * 2 + width * 4 + gap * 3
    row_h = height + 73
    canvas = Image.new("RGB", (page_w, 142 + row_h * len(cases)), "#101923")
    draw = ImageDraw.Draw(canvas)
    f = ImageFont.load_default
    draw.text((margin, 17), "Kodak24  |  Route 4 tuning", font=f(size=36), fill="#ecf5fa")
    draw.text((margin, 66), "Measured examples from scenes outside the three-scene pilot. COCO references show other content.",
              font=f(size=17), fill="#afc3d2")
    for col, title in enumerate(titles):
        draw.text((margin + col * (width + gap), 109), title, font=f(size=21), fill="#ecf5fa")
    for i, row in enumerate(cases):
        y = 146 + row_h * i
        source, style = row["source"], row["style"]
        assets = (inputs / source_index[source]["path"], inputs / style_index[style]["refs"][0]["path"],
                  report / row["baseline_image"], report / row["adaptive_image"])
        draw.text((margin, y), f"{source}  /  {style.replace('_', ' ')}", font=f(size=18), fill="#ecf5fa")
        for col, asset in enumerate(assets):
            x = margin + col * (width + gap)
            top = y + 26
            arm = {2: "baseline", 3: "adaptive"}.get(col)
            active = arm == row["selected"]
            draw.rounded_rectangle((x, top, x + width, top + height), radius=8, fill="#1e2c38",
                                   outline="#78e3b0" if active else "#34495a", width=2)
            with Image.open(asset) as opened:
                image = ImageOps.contain(opened.convert("RGB"), (width - 12, height - 12), Image.Resampling.LANCZOS)
            canvas.paste(image, (x + (width - image.width) // 2, top + (height - image.height) // 2))
            if arm:
                footer = (f"CSD {metric(row, arm, 'csd'):.3f}  |  SSIM {metric(row, arm, 'ssim'):.3f}"
                          + ("  |  Selected" if active else ""))
                draw.text((x, top + height + 8), footer, font=f(size=16),
                          fill="#78e3b0" if active else "#afc3d2")
    canvas.save(path, quality=94, optimize=True, subsampling=0)


def settings_table(rows, report):
    values = [[], []]
    for row in rows:
        for index, arm in enumerate(("adaptive", "selected")):
            receipt = (report / row[f"{arm}_image"]).with_suffix(".json")
            data = load_json(receipt)
            if data["output_sha256"] != row[f"{arm}_sha256"]:
                raise ValueError(f"Receipt and selection disagree for {receipt}")
            values[index].append(data)
    lines = ["| 实际运行设置 | 逐图调参候选范围 | 发布结果范围 |", "| --- | ---: | ---: |"]
    for key, label in SETTINGS.items():
        ranges = []
        for receipts in values:
            lo = min(r[key] for r in receipts)
            hi = max(r[key] for r in receipts)
            ranges.append(f"{lo:g}" if lo == hi else f"{lo:g}–{hi:g}")
        lines.append(f"| {label} | {' | '.join(ranges)} |")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "input")
    parser.add_argument("--report", type=Path, default=HERE / "report")
    args = parser.parse_args()
    manifest = load_json(args.input / "manifest.json")
    sources = {row["id"]: row for row in manifest["sources"]}
    styles = {row["id"]: row for row in manifest["styles"]}
    expected = {(s, t) for s in sources for t in styles}
    rows = read_rows(args.report / "selection.csv")
    paired = {(row["source"], row["style"]) for row in rows
              if row["status"] == "paired" and row["selected"] in ("baseline", "adaptive")
              and row["reason"] in REASONS}
    if len(expected) != 528 or len(rows) != 528 or paired != expected:
        parser.error(f"Final brief requires all 528 paired selections. Found {len(paired)}.")
    metrics = {(r["source"], r["style"]): r for r in read_rows(args.report / "metrics.csv")}
    for row in rows:
        key = row["source"], row["style"]
        if metrics[key]["output_sha256"] != row["selected_sha256"]:
            raise ValueError(f"Published metrics disagree with selection for {key}")
    if not (args.report / "index.html").is_file():
        parser.error("Missing final HTML gallery. Run report.py first.")

    parts = ["# A1 · Kodak24 权重融合逐图调参结果", "",
             "24 张 Kodak 图像分别生成 22 种风格。每组比较固定配方与由源图特征和目标风格确定的调参配方。",
             "固定配方采用加噪强度 0.62、CFG 2.8、风格增益 3、内容增益 1 和 18 步去噪。"
             "每组共比较两张生成图，按目标风格 CSD 和源图结构门槛发布其中一张。", "",
             "[逐组合图册](index.html) · [逐组选择记录](selection.csv) · [发布结果指标](metrics.csv) · "
             "[选择证据](selection_provenance.json) · [调参配方与规则](../TUNING.md)", "",
             "## 配对结果", ""]
    groups = (("全部 24 张图", rows),
              ("21 张调参配方初拟时未使用的源图", [r for r in rows if r["source"] not in PILOT]),
              ("3 张用于初拟调参配方的先导图", [r for r in rows if r["source"] in PILOT]))
    for title, group in groups:
        parts.extend(table(group, title))
    parts += ["两类场景都用同一组图像的 CSD 和 SSIM 选择最终输出。发布图的均值反映这批样本上的选择结果，"
              "而固定参数与调参候选的全量配对均值直接反映两套生成配方在同批样本上的差异。"
              "CSD 衡量目标风格中心匹配，SSIM 衡量像素或粗尺度亮度结构，物体身份与数量通过图册目视核查。", "",
              "## 参数范围", "", *settings_table(rows, args.report), "",
              "## 实际配对样例", "",
              "每种选择情况展示一组可用样例。风格参考图来自归档 COCO 场景，"
              "绿色边框标记最终入选图，样例用于说明选择过程。", "",
              "以 Kodak14 漂流图的 Pop Art 为例，调参后的救生衣和船桨在画面中更容易区分，"
              "但部分乘员被画上了原图中没有的头盔。目标风格评分和结构评分仍会漏掉这种局部语义变化。"
              "[原图](../input/sources/kodim14.png) · [固定参数](../../out/full24_baseline/kodim14/Pop_Art.png) · "
              "[按图调参](../../out/full24_adaptive/kodim14/Pop_Art.png)", "",
              "![Kodak 原图、风格参考、固定与调参结果](tuning-examples.jpg)", ""]
    cases = featured(rows)
    draw_sheet(args.report / "tuning-examples.jpg", cases, sources, styles, args.input, args.report)
    (args.report / "调参结果.md").write_text("\n".join(parts), encoding="utf-8")
    print(args.report / "调参结果.md")


if __name__ == "__main__":
    main()
