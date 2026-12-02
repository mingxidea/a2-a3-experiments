"""Build the offline Kodak24 route 4 report from verified PNG receipts."""
import argparse
from collections import defaultdict
import csv
import html
import json
import os
from pathlib import Path
from statistics import mean

from experiments.kodak_style_routes.evaluate import (
    BASE, Image, atomic_json, fmt, metrics, np, pixels, sha, structural_similarity, write_csv,
)

HERE = Path(__file__).resolve().parent


def relative(path, report):
    return Path(os.path.relpath(path, report)).as_posix()


def collect(manifest, input_dir, outputs, report):
    images, rows = {}, []
    for style in manifest["styles"]:
        for ref in style["refs"]:
            reference = input_dir / ref["path"]
            if sha(reference) != ref["sha256"]:
                raise ValueError(f"Reference hash mismatch: {reference}")
    for source in manifest["sources"]:
        source_id = source["id"]
        raw = input_dir / source["path"]
        raw_hash = sha(raw)
        if raw_hash != source["sha256"]:
            raise ValueError(f"Source hash mismatch: {raw}")
        images[raw_hash] = raw
        rgb = pixels(raw)
        for style in manifest["styles"]:
            style_id = style["id"]
            png = outputs / source_id / f"{style_id}.png"
            receipt_path = png.with_suffix(".json")
            package = png.with_suffix(".zip")
            row = dict(source=source_id, style=style_id, status="pending", ssim=None,
                       raw_csd=None, csd=None, csd_gain=None, raw_top1=None,
                       top1=None, predicted_style="", source_sha256=raw_hash, output_sha256="",
                       original=relative(raw, report), output="", receipt="", package="",
                       sigma=None, style_gain=None, denoise_steps=None, cfg=None)
            if all(p.is_file() for p in (png, receipt_path, package)):
                receipt = json.loads(receipt_path.read_bytes())
                output_hash = sha(png)
                expected = dict(source_id=source_id, style_id=style_id, arm="both",
                                content_gain=1, seed=42, output_sha256=output_hash,
                                style_sha256=style["bank_sha256"])
                if any(receipt.get(k) != v for k, v in expected.items()):
                    raise ValueError(f"Unexpected route 4 receipt: {receipt_path}")
                with Image.open(png) as opened:
                    if list(opened.size) != receipt["output_size"]:
                        raise ValueError(f"Output dimensions differ from receipt: {png}")
                score = structural_similarity(
                    rgb, pixels(png, (rgb.shape[1], rgb.shape[0])), channel_axis=-1,
                    data_range=255, gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
                images[output_hash] = png
                row.update(status="observed", ssim=float(score), output_sha256=output_hash,
                           output=relative(png, report), receipt=relative(receipt_path, report),
                           package=relative(package, report),
                           **{k: receipt[k] for k in ("sigma", "style_gain", "denoise_steps", "cfg")})
            rows.append(row)
    return images, rows


def measure_csd(images, rows, manifest, report):
    card, _, centers, counts = metrics.frozen_reference(
        metrics.WORK / "phase2-v2", metrics.PHASE2 / "model-v2")
    identity = metrics.features.encoder_identity()
    if identity != card["encoder_identity"]:
        raise ValueError("Frozen CSD encoder identity mismatch")
    names = card["raters"]
    if set(names) != {r["id"] for r in manifest["styles"]}:
        raise ValueError("Frozen classifier style roster differs")
    device = metrics.features.device_name()
    cache = report / "csd_cache.npz"
    cache_identity = json.dumps({"identity": identity, "device": device,
                                 "torch": metrics.torch_version()}, sort_keys=True)
    previous = BASE / "report" / cache.name
    if not cache.exists() and previous.is_file():
        with np.load(previous, allow_pickle=False) as data:
            if data["identity"].item() == cache_identity:
                cache.write_bytes(previous.read_bytes())
    encoded = metrics.embedding_cache(images, cache, identity, "csd", 768, device,
                                      lambda: metrics.features.encoders.load_encoder("csd", device), 0)
    scores = {key: np.clip(encoded[key] @ centers.T, -1, 1) for key in images}
    for row in rows:
        if row["status"] != "observed":
            continue
        target = names.index(row["style"])
        raw = scores[row["source_sha256"]]
        output = scores[row["output_sha256"]]
        predicted = int(output.argmax())
        row.update(raw_csd=float(raw[target]), csd=float(output[target]),
                   csd_gain=float(output[target] - raw[target]),
                   raw_top1=int(target == int(raw.argmax())), top1=int(target == predicted),
                   predicted_style=names[predicted])
    return dict(csd_encoder_identity=identity, csd_train_counts=counts, device=device)


def summarize(rows, selection):
    groups = defaultdict(list)
    for row in rows:
        for key in (("overall", "all"), ("source", row["source"]), ("style", row["style"])):
            groups[key].append(row)
    summary = []
    for (scope, label), group in sorted(groups.items()):
        observed = [row for row in group if row["status"] == "observed"]
        result = dict(scope=scope, label=label, observed=len(observed), expected=len(group))
        for k in ("ssim", "raw_csd", "csd", "csd_gain", "raw_top1", "top1"):
            values = [r[k] for r in observed if r[k] is not None]
            result[k] = mean(values) if values else None
        gains = [r["csd_gain"] for r in observed if r["csd_gain"] is not None]
        result["positive_gain"] = sum(gain > 0 for gain in gains) if gains else None
        paired = [selection.get((row["source"], row["style"]), {}) for row in observed]
        paired = [row for row in paired if row.get("status") == "paired"]
        result["paired_candidates"] = len(paired)
        for arm in ("baseline", "adaptive"):
            result[f"selected_{arm}"] = sum(row["selected"] == arm for row in paired)
            for field in ("ssim", "structure", "csd", "top1"):
                values = [float(row[f"{arm}_{field}"]) for row in paired if row.get(f"{arm}_{field}")]
                result[f"{arm}_{field}"] = mean(values) if values else None
        summary.append(result)
    return summary


def gallery(rows, summary, manifest, input_dir, report, selection):
    esc = html.escape

    def image(label, path, footer=""):
        label, path = esc(label), esc(path)
        body = (f'<a href="{path}"><img loading="lazy" src="{path}" alt="{label}"></a>'
                if path else '<div class="pending">待回传</div>')
        return f"<figure><figcaption>{label}</figcaption>{body}<small>{footer}</small></figure>"

    refs = {s["id"]: s["refs"] for s in manifest["styles"]}
    overall = summary[0]
    parts = ["""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>A1 · Kodak24 权重融合风格迁移图册</title>
<style>
body{margin:2rem auto;padding:0 1rem;max-width:1200px;background:#f5f5f1;color:#202727;font:16px/1.55 system-ui}
a{color:#075985}h1{font-size:2rem}summary{cursor:pointer;padding:.65rem;border-bottom:1px solid #ccd3d0}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.7rem}figure{margin:0;padding:.55rem;background:white}
img,.pending{width:100%;height:auto;aspect-ratio:3/2;object-fit:contain;background:#e8ece9;display:block}
.pending{display:grid;place-content:center}td,th{text-align:left;padding:.35rem;border-bottom:1px solid #cfd6d3}
.scroll{overflow-x:auto}details details{padding-left:.8rem}
@media(max-width:640px){.grid{grid-template-columns:1fr}}
</style><h1>A1 · Kodak24 权重融合风格迁移图册</h1>""",
        f'<p>已核验 {overall["observed"]}/{overall["expected"]} 个原图与目标风格组合。</p>',
        '<p>SSIM 比较输出与 Kodak 原图的像素结构。CSD 比较图像与冻结训练集目标风格中心的余弦。'
        'Δ CSD 是输出减同源原图。Top-1 表示目标在 22 个风格中心中排名第一。'
        '各指标按已回传的同源同目标组合汇总。COCO 参考展示目标风格在其他场景中的外观。</p>',
        ('<p>固定参数与逐图调参候选按目标 CSD、源图 SSIM 和粗尺度灰度 SSIM 选择。'
         '入选图上的这些分数同时参与筛选。语义保留可逐图查看原图与两份候选。</p>'
         if selection else ''),
        '<p><a href="metrics.csv">逐图指标</a> · <a href="summary.csv">总体与分组汇总</a> · '
        + ('<a href="selection.csv">候选比较与选择</a> · ' if selection else '') +
        '<a href="#source">按原图</a> · <a href="#style">按风格</a></p>',
        '<div class="scroll"><table><tr><th>覆盖</th><th>SSIM</th><th>原图 CSD</th><th>输出 CSD</th>'
        '<th>Δ CSD</th><th>原图 Top-1</th><th>输出 Top-1</th></tr><tr>',
        f'<td>{overall["observed"]}/{overall["expected"]}</td>',
        *(f'<td>{fmt(overall[k])}</td>' for k in ("ssim", "raw_csd", "csd", "csd_gain", "raw_top1", "top1")),
        '</tr></table></div>']
    if overall["paired_candidates"]:
        parts.append(f'<p>{overall["paired_candidates"]} 组候选中采用逐图调参 '
                     f'{overall["selected_adaptive"]} 组，采用固定参数 {overall["selected_baseline"]} 组。</p>')
        parts.append('<div class="scroll"><table><tr><th>候选</th><th>SSIM</th><th>粗尺度 SSIM</th>'
                     '<th>CSD</th><th>Top-1</th></tr>')
        for arm, title in (("baseline", "固定参数"), ("adaptive", "逐图调参")):
            values = "".join(f'<td>{fmt(overall[f"{arm}_{k}"])}</td>'
                             for k in ("ssim", "structure", "csd", "top1"))
            parts.append(f'<tr><td>{title}</td>{values}</tr>')
        parts.append('</table></div>')
    for scope in ("source", "style"):
        label = "按原图" if scope == "source" else "按风格"
        other = "style" if scope == "source" else "source"
        parts.append(f'<h2 id="{scope}">{label}</h2>')
        groups = {r["label"]: r for r in summary if r["scope"] == scope}
        for key, group in groups.items():
            parts.append(f'<details><summary>{esc(key)} · {group["observed"]}/{group["expected"]}'
                         f' · SSIM {fmt(group["ssim"])} · Δ CSD {fmt(group["csd_gain"])}'
                         f' · Top-1 {fmt(group["top1"])}</summary>')
            for row in rows:
                if row[scope] != key:
                    continue
                reference, *others = refs[row["style"]]
                links = " · ".join(f'<a href="{esc(relative(input_dir / r["path"], report))}">参考 {i}</a>'
                                   for i, r in enumerate(others, start=2))
                parts.append(f'<details open><summary>{esc(row[other])}</summary><div class="grid">')
                parts.append(image("Kodak 原图", row["original"], f'目标 CSD {fmt(row["raw_csd"])}'))
                parts.append(image("COCO 风格参考", relative(input_dir / reference["path"], report), links))
                settings = (f'<br>σ {row["sigma"]} · 风格增益 {row["style_gain"]} · '
                            f'{row["denoise_steps"]} 步 · CFG {row["cfg"]}' if row["output"] else "")
                if row["output"]:
                    settings += (f'<br><a href="{esc(row["receipt"])}">收据</a> · '
                                 f'<a href="{esc(row["package"])}">码包</a>')
                comparison = selection.get((row["source"], row["style"]))
                if comparison and comparison["status"] == "paired":
                    choice = comparison["selected"]
                    for arm, label in (("baseline", "固定参数"), ("adaptive", "逐图调参")):
                        candidate = comparison.get(f"{arm}_image", "")
                        title = (f'<a href="{esc(candidate)}">{label}</a>'
                                 if candidate and (report / candidate).is_file() else label)
                        measured = [comparison.get(f"{arm}_{k}") for k in ("ssim", "csd", "structure")]
                        ssim, csd, structure = (fmt(float(v)) if v else "—" for v in measured)
                        tag = "（选用）" if choice == arm else ""
                        settings += f'<br>{title}{tag} · SSIM {ssim} · CSD {csd} · 粗尺度 SSIM {structure}'
                parts.append(image("路线 4 输出", row["output"], f'SSIM {fmt(row["ssim"])} · '
                                   f'CSD {fmt(row["csd"])} · Δ {fmt(row["csd_gain"])}'
                                   + (f' · {esc(row["predicted_style"])}' if row["predicted_style"] else "")
                                   + settings))
                parts.append("</div></details>")
            parts.append("</details>")
    (report / "index.html").write_text("\n".join(parts), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "input")
    parser.add_argument("--out", type=Path, default=BASE / "out" / "full24")
    parser.add_argument("--report", type=Path, default=HERE / "report")
    parser.add_argument("--ssim-only", action="store_true")
    args = parser.parse_args()
    args.report.mkdir(parents=True, exist_ok=True)
    manifest_path = args.input / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    images, rows = collect(manifest, args.input, args.out, args.report)
    provenance = {} if args.ssim_only else measure_csd(images, rows, manifest, args.report)
    selection = {}
    selection_path = args.report / "selection.csv"
    if selection_path.is_file():
        with selection_path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                selection[row["source"], row["style"]] = row
        for row in rows:
            decision = selection.get((row["source"], row["style"]), {})
            if decision.get("status") == "paired" and row["output_sha256"] != decision["selected_sha256"]:
                raise ValueError(f"Published output differs from selection for {row['source']}/{row['style']}")
    summary = summarize(rows, selection)
    write_csv(args.report / "metrics.csv", rows)
    write_csv(args.report / "summary.csv", summary)
    gallery(rows, summary, manifest, args.input, args.report, selection)
    atomic_json(args.report / "receipt.json", dict(
        **provenance, manifest_sha256=sha(manifest_path), overall=summary[0], unique_images=len(images),
        ssim="RGB, bicubic to original size, gaussian sigma 1.5, population covariance"))
    print(summary[0], flush=True)


if __name__ == "__main__":
    main()
