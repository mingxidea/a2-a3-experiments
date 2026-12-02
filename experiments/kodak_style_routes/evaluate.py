"""Evaluate observed Kodak route images and assemble an offline comparison gallery."""

import argparse
import csv
import hashlib
import html
from itertools import combinations
import json
import os
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from preference_model.omni22 import phase3_receivers as metrics
from style_condition.phase3_cloud import atomic_json

BASE = Path(__file__).resolve().parent
HISTORICAL_TEACHERS = BASE.parents[1] / "work/omni22/spatial-qwen/kodak-anchor-set/teacher-jobs.json"
ROUTES = ("route1", "route3", "route4")
ROUTE_LABELS = {"input": "Kodak 原图", "route1": "路线 1 · 内容锚点",
                "route3": "路线 3 · 严格单向量", "route4": "路线 4 · 权重融合"}
FIELDS = ("source_ssim", "style_cosine", "style_delta", "target_top1")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pixels(path, size=None):
    with Image.open(path) as opened:
        rgb = opened.convert("RGB")
        if size and rgb.size != size:
            rgb = rgb.resize(size, Image.Resampling.BICUBIC)
        return np.asarray(rgb)


def fmt(value):
    return "—" if value is None else f"{value:.3f}"


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect(args, manifest):
    images, rows = {}, []
    for source in manifest["sources"]:
        stem = source["id"]
        original = args.input / source["path"]
        source_hash = sha(original)
        if source_hash != source["sha256"]:
            raise ValueError(f"Source fingerprint mismatch: {original}")
        images[source_hash] = original
        rgb = pixels(original)
        for style in manifest["styles"]:
            key = style["id"]
            for route in ("input", *ROUTES):
                path = original if route == "input" else args.out / route / stem / f"{key}.png"
                found = path.is_file()
                value, fingerprint = None, ""
                if found:
                    fingerprint = sha(path)
                    if route != "input":
                        receipt_path = path.with_suffix(".json")
                        if receipt_path.is_file():
                            receipt = json.loads(receipt_path.read_bytes())
                            actual = receipt.get("png_sha256") or receipt.get("output_sha256")
                            if actual and fingerprint != actual:
                                raise ValueError(f"Route fingerprint mismatch: {path}")
                    images[fingerprint] = path
                    value = (1.0 if route == "input" else structural_similarity(
                        rgb, pixels(path, (rgb.shape[1], rgb.shape[0])),
                        channel_axis=-1, data_range=255, gaussian_weights=True,
                        sigma=1.5, use_sample_covariance=False))
                rows.append(dict(source=stem, style=key, route=route,
                                 status="observed" if found else "pending",
                                 source_ssim=value, style_cosine=None, style_delta=None,
                                 target_top1=None, predicted_style="", sha256=fingerprint,
                                 source_sha256=source_hash, image=path if found else None))
    return images, rows


def gallery(args, rows, summary, manifest):
    def link(path):
        return html.escape(Path(os.path.relpath(path, args.report)).as_posix(), quote=True)

    def tile(row):
        route = row["route"]
        label = ROUTE_LABELS[route]
        if not row["image"]:
            return f'<figure><figcaption>{label}</figcaption><div class="empty">待回传</div></figure>'
        url = link(row["image"])
        stats = (f"SSIM {fmt(row['source_ssim'])} · CSD {fmt(row['style_cosine'])} "
                 f"· Δ {fmt(row['style_delta'])}")
        control = ""
        if route == "route4":
            content_path = (row["image"].parents[1] / "controls" / row["source"] /
                            row["style"] / "content_only.png")
            if content_path.is_file():
                control = (f'<small><a href="{link(content_path)}">'
                           '仅内容向量 · 同一风格文本</a></small>')
        return (f'<figure><figcaption>{label}</figcaption><a href="{url}">'
                f'<img loading="lazy" src="{url}" alt="{row["source"]} {row["style"]} {label}"></a>'
                f'<small>{stats}</small>{control}</figure>')

    styles = {style["id"]: style for style in manifest["styles"]}

    def reference_tile(style):
        reference, *others = styles[style]["refs"]
        url = link(args.input / reference["path"])
        source = html.escape(reference["source_id"])
        other_links = " · ".join(
            f'<a href="{link(args.input / ref["path"])}">参考 {i}</a>'
            for i, ref in enumerate(others, start=2))
        return ('<figure><figcaption>COCO 风格参考 · 不同场景</figcaption>'
                f'<a href="{url}" title="{source}"><img loading="lazy" src="{url}" '
                f'alt="{html.escape(style)} 的跨场景 COCO 风格参考"></a>'
                f'<small>{other_links}</small></figure>')

    grouped = {}
    for r in rows:
        grouped.setdefault((r["source"], r["style"]), []).append(r)
    out = ['<!doctype html><html lang="zh-CN"><meta charset="UTF-8">',
           '<meta name="viewport" content="width=device-width,initial-scale=1"><title>Kodak 风格路线对照</title>',
           '<style>body{max-width:1330px;margin:2rem auto;padding:0 1rem;background:#101820;color:#eef3f5;'
           'font:16px/1.5 system-ui}a{color:#a5e2ff}table{border-collapse:collapse;margin:1rem 0}'
           'td,th{padding:.45rem .9rem;text-align:left;border-bottom:1px solid #42515c}'
           '.row{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:.7rem}'
           'figure{margin:0;background:#233039;padding:.5rem}img{display:block;width:100%;height:'
           'auto;aspect-ratio:3/2;object-fit:contain}.empty{padding:20% 5%}small{display:block}'
           'summary{cursor:pointer;margin:1rem 0}.table-scroll{overflow-x:auto}'
           '@media(max-width:840px){.row{grid-template-columns:repeat(3,minmax(0,1fr))}}'
           '@media(max-width:580px){.row{grid-template-columns:repeat(2,minmax(0,1fr))}'
           'td,th{padding:.35rem .55rem}}'
           '</style><h1>Kodak 风格路线对照</h1>',
           '<p>SSIM 对齐各自 Kodak 原图后计算。CSD 为与独立冻结训练集风格中心的余弦。'
           'Δ 为相对同源原图的目标风格余弦变化。Top-1 为 22 类中目标类排名第一的比例。'
           '这些自动指标分别反映源图像素结构和外观相似性。原图按目标风格展开，每张重复 22 次。'
           '路线覆盖不同时，各路线总体均值基于各自已回传图像。</p>',
           '<p><a href="metrics.csv">逐图指标</a> · <a href="summary.csv">分组汇总</a> · '
           '<a href="paired.csv">同源同目标配对差值</a> · '
           '<a href="#style">按风格</a> · <a href="#source">按原图</a></p>',
           '<div class="table-scroll"><table><tr><th>路线</th><th>图数</th><th>SSIM</th><th>CSD</th><th>Δ CSD</th><th>Top-1</th></tr>']
    if args.historical_teachers.is_file():
        out.insert(-1, '<p><a href="historical_teacher_ssim.csv">历史 Pop Art 同图教师 SSIM</a>'
                   '。仅覆盖 3/66 个原图与风格组合，比较与历史生成图的一致性。主评价使用独立冻结 CSD。'
                   '</p>')
    additional = ((args.report / "contact-sheets/featured.jpg", "三组重点对照图"),
                  (args.out / "route4/style_lora_ranked.csv", "风格增量融合排序"))
    links = " · ".join(f'<a href="{link(path)}">{label}</a>' for path, label in additional
                       if path.is_file())
    if links:
        out.insert(-1, f"<nav>{links}</nav>")
    for r in summary:
        if r["scope"] == "overall":
            stats = "".join(f"<td>{fmt(r[k])}</td>" for k in FIELDS)
            out.append(f'<tr><td>{ROUTE_LABELS[r["route"]]}</td><td>{r["observed"]}/{r["expected"]}</td>{stats}</tr>')
    out.append("</table></div>")
    for scope, group, inner in (("style", "styles", "sources"), ("source", "sources", "styles")):
        out.append(f'<h2 id="{scope}">' + ("按风格" if scope == "style" else "按原图") + "</h2>")
        for item in manifest[group]:
            key = item["id"]
            out.append(f'<details><summary>{html.escape(key)}</summary>')
            for nested in manifest[inner]:
                other = nested["id"]
                pair = (other, key) if scope == "style" else (key, other)
                out.append(f'<h3>{html.escape(other)}</h3><div class="row">')
                original, *outputs = grouped[pair]
                out.extend((tile(original), reference_tile(pair[1]), *(tile(r) for r in outputs)))
                out.append("</div>")
            out.append("</details>")
    (args.report / "index.html").write_text("\n".join(out), encoding="utf-8")


def historical_teacher_scores(args, rows):
    path = args.historical_teachers
    if not path.is_file():
        return None
    lookup = {(r["source_id"], r["condition"]): r for r in json.loads(path.read_bytes())}
    secondary = []
    for row in rows:
        teacher = lookup.get((row["source"], row["style"]))
        if teacher is None:
            continue
        if teacher["source_sha256"] != row["source_sha256"]:
            raise ValueError("Historical teacher uses different source bytes")
        target_path = path.parent / teacher["target"]
        if sha(target_path) != teacher["target_sha256"]:
            raise ValueError("Historical teacher fingerprint differs")
        score = None
        if row["image"]:
            ref = pixels(target_path)
            score = structural_similarity(
                ref, pixels(row["image"], (ref.shape[1], ref.shape[0])),
                channel_axis=-1, data_range=255, gaussian_weights=True,
                sigma=1.5, use_sample_covariance=False)
        secondary.append(dict(source=row["source"], style=row["style"], route=row["route"],
                              status=row["status"], teacher_ssim=score,
                              output_sha256=row["sha256"], teacher_sha256=teacher["target_sha256"]))
    if secondary:
        write_csv(args.report / "historical_teacher_ssim.csv", secondary)
    return dict(rows=len(secondary), teacher_manifest_sha256=sha(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("input", "out", "report"):
        parser.add_argument(f"--{key}", type=Path, default=BASE / key)
    parser.add_argument("--ssim-only", action="store_true")
    parser.add_argument("--historical-teachers", type=Path, default=HISTORICAL_TEACHERS)
    args = parser.parse_args()
    args.report.mkdir(parents=True, exist_ok=True)
    manifest_path = args.input / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    images, rows = collect(args, manifest)
    provenance = {}
    if not args.ssim_only:
        card, _, centers, counts = metrics.frozen_reference(
            metrics.WORK / "phase2-v2", metrics.PHASE2 / "model-v2")
        identity = metrics.features.encoder_identity()
        if identity != card["encoder_identity"]:
            raise ValueError("Frozen CSD encoder identity mismatch")
        names = card["raters"]
        if set(names) != {r["id"] for r in manifest["styles"]}:
            raise ValueError("Frozen classifier style roster differs")
        device = metrics.features.device_name()
        encoded = metrics.embedding_cache(images, args.report / "csd_cache.npz", identity,
                                          "csd", 768, device,
                                          lambda: metrics.features.encoders.load_encoder("csd", device), 0)
        scores = {key: np.clip(encoded[key] @ centers.T, -1, 1) for key in images}
        for row in rows:
            if row["image"] is None:
                continue
            target = names.index(row["style"])
            similarities = scores[row["sha256"]]
            predicted = int(np.argmax(similarities))
            row.update(style_cosine=float(similarities[target]),
                       style_delta=float(similarities[target] - scores[row["source_sha256"]][target]),
                       target_top1=int(target == predicted), predicted_style=names[predicted])
        provenance = dict(csd_encoder_identity=identity, csd_train_counts=counts, device=device)
    summary = []
    for scope, selector in (("overall", None), ("source", "sources"), ("style", "styles")):
        labels = ["all"] if selector is None else [row["id"] for row in manifest[selector]]
        for label in labels:
            for route in ("input", *ROUTES):
                subset = [r for r in rows if r["route"] == route and
                          (scope == "overall" or r[scope] == label)]
                observed = [r for r in subset if r["image"]]
                result = dict(scope=scope, label=label, route=route,
                              observed=len(observed), expected=len(subset))
                for field in FIELDS:
                    vals = [r[field] for r in observed if r[field] is not None]
                    result[field] = mean(vals) if vals else None
                summary.append(result)
    csv_rows = [dict(row, image=Path(os.path.relpath(row["image"], args.report)).as_posix()
                     if row["image"] else "") for row in rows]
    by_route = {route: {(row["source"], row["style"]): row for row in rows
                        if row["route"] == route and row["image"]} for route in ROUTES}
    paired = []
    for first, second in combinations(ROUTES, 2):
        left, right = by_route[first], by_route[second]
        overlap = sorted(left.keys() & right.keys())
        result = dict(route_a=first, route_b=second, paired_count=len(overlap))
        for field in FIELDS:
            deltas = [right[key][field] - left[key][field] for key in overlap
                      if left[key][field] is not None and right[key][field] is not None]
            result[f"{field}_b_minus_a"] = mean(deltas) if deltas else None
        paired.append(result)
    write_csv(args.report / "metrics.csv", csv_rows)
    write_csv(args.report / "summary.csv", summary)
    write_csv(args.report / "paired.csv", paired)
    secondary = historical_teacher_scores(args, rows)
    gallery(args, rows, summary, manifest)
    atomic_json(args.report / "receipt.json", dict(**provenance, manifest_sha256=sha(manifest_path),
                historical_teacher_evaluation=secondary,
                ssim="RGB, bicubic to original size, gaussian sigma 1.5, population covariance",
                counts=[r for r in summary if r["scope"] == "overall"], unique_images=len(images)))
    print(f"{args.report / 'index.html'} ({len(images)} unique observed images)", flush=True)


if __name__ == "__main__":
    main()
