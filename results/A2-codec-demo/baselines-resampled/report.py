"""Audit and compare Kodak resampling experiments using actual coded bytes."""
import csv
import hashlib
import itertools
import json
import math
import statistics
import struct
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageChops

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
A3 = ROOT / "results/A3/rd-k32768/points_all_metrics.csv"
SOURCES = {"kodim03", "kodim13", "kodim23"}
STYLES = {"Pixel", "3D_Chibi", "Pop_Art", "Paper_Cutting"}
CODECS = {"vtm_yuv444", "mbt2018", "cheng2020-anchor"}
METRICS = ("psnr_db", "ssim", "lpips", "clip_i", "ms_ssim", "dists", "topiq_fr",
           "dinov2", "liqe", "qualiclip", "qrealign", "topiq_nr")
LOW = {"lpips", "dists"}
DISPLAY = {"liqe": "LIQE", "qrealign": "Q-ReAlign", "topiq_nr": "TOPIQ-NR", "dinov2": "DINOv2"}
NR = ("liqe", "qualiclip", "qrealign", "topiq_nr")
CAP = .24
VTM = "vtm_yuv444"
COMPRESSAI_IDS = {"mbt2018": 1, "cheng2020-anchor": 2}
LEARNED_HEADER = struct.Struct(">4sBBHHHHHHII")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (HERE / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def group(rows, *columns):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[c] for c in columns)].append(row)
    return result


def verify_container(row, packet, dimensions):
    sw, sh = (round(d * float(row["scale"])) for d in dimensions)
    assert sw % 64 == sh % 64 == 0
    if row["base_codec"] == VTM:
        assert struct.unpack_from("<HH", packet) == dimensions
        assert packet[4:].startswith((b"\0\0\1", b"\0\0\0\1"))
    else:
        magic, model, quality, ow, oh, w, h, latent_h, latent_w, y_len, z_len = LEARNED_HEADER.unpack_from(packet)
        assert magic == b"CAS1" and model == COMPRESSAI_IDS[row["base_codec"]]
        assert row["setting"].endswith(f"_q{quality}")
        assert (ow, oh, w, h) == (*dimensions, sw, sh)
        assert min(latent_h, latent_w, y_len, z_len) > 0
        assert LEARNED_HEADER.size + y_len + z_len == len(packet)


def controls(path, family, expected):
    rows = read(path)
    identities = {(r["source"], r["codec"], r["setting"]) for r in rows}
    if len(rows) != len(identities) or len(rows) != expected:
        raise ValueError(f"Expected {expected} distinct measurements in {path}")
    for row in rows:
        source, codec = row["source"], row["codec"]
        row["base_codec"] = codec.removesuffix("_resampled")
        row["variant"] = family
        assert source in SOURCES and row["base_codec"] in CODECS
        assert codec.endswith("_resampled") == (family == "resampled")
        image, ref, stream = (ROOT / row[k] for k in ("image", "reference", "stream"))
        for name, checksum in ((image, "sha256"), (ref, "reference_sha256"),
                               (stream, "bitstream_sha256")):
            assert sha(name) == row[checksum], name
        with Image.open(ref) as source_image, Image.open(image) as decoded:
            dimensions = source_image.size
            assert decoded.size == dimensions, image
            decoded.verify()
        size = stream.stat().st_size
        assert size == int(row["bitstream_bytes"]) > 0
        if family == "resampled":
            verify_container(row, stream.read_bytes(), dimensions)
        row["bpp"] = float(row["bpp"])
        row["bpp_check_abs_error"] = abs(row["bpp"] - size * 8 / math.prod(dimensions))
        assert row["bpp_check_abs_error"] <= 1e-12
        for metric in METRICS:
            row[metric] = float(row[metric])
            assert math.isfinite(row[metric]), (metric, image)
    return rows


def front(rows, metric):
    sign = -1 if metric in LOW else 1
    for rate, points in group(rows, "bpp").items():
        best = max(sign * r[metric] for r in points)
        better_or_equal_at_lower = any(r["bpp"] < rate[0] and sign * r[metric] >= best for r in rows)
        if not better_or_equal_at_lower:
            yield from (r for r in points if sign * r[metric] == best)


def pareto(controls):
    result = []
    for (source, codec), rows in sorted(group([r for r in controls if r["bpp"] < CAP],
                                             "source", "base_codec").items()):
        for scope in ("native", "resampled", "combined"):
            candidates = [r for r in rows if scope == "combined" or r["variant"] == scope]
            for metric in METRICS:
                reached = sorted(front(candidates, metric), key=lambda r: (r["bpp"], r["setting"]))
                for r in reached:
                    result.append(dict(source=source, codec=codec, frontier=scope, metric=metric,
                                       objective="min" if metric in LOW else "max", n_candidates=len(candidates),
                                       setting=r["setting"], variant=r["variant"], scale=r["scale"], bpp=r["bpp"],
                                       score=r[metric], image=r["image"], sha256=r["sha256"], stream=r["stream"]))
    save("pareto_comparison_under_024.csv", result)
    return result


def summary_for_plot(controls):
    summaries = []
    for (codec, scale, setting), rows in group(controls, "base_codec", "scale", "setting").items():
        if ({r["source"] for r in rows} != SOURCES or len(rows) != len(SOURCES) or
                any(r["bpp"] >= CAP for r in rows)):
            continue
        summaries.append(dict(codec=codec, scale=float(scale), setting=setting,
                              **{k: statistics.mean(r[k] for r in rows) for k in ("bpp", *DISPLAY)}))
    return summaries


def plot(controls):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summaries = summary_for_plot(controls)
    a3 = [r for r in read(A3) if r["method"] == "RD K=32768"]
    if len(a3) != 84:
        raise ValueError(f"Expected all 84 A3 K=32768 RD scores, got {len(a3)}")
    for row in a3:
        if any(not row[metric] or not math.isfinite(float(row[metric])) for metric in DISPLAY):
            raise ValueError(f"Incomplete A3 scores: {row['image']}")
    for (source,), conventional in group(controls, "source").items():
        references = {r["reference"] for r in conventional + [r for r in a3 if r["source"] == source]}
        canonical = ROOT / sorted(references)[0]
        with Image.open(canonical) as original:
            expected = original.convert("RGB")
        for reference in references:
            with Image.open(ROOT / reference) as actual:
                assert actual.size == expected.size
                assert ImageChops.difference(expected, actual.convert("RGB")).getbbox() is None, reference
    a3_points = []
    for (tag,), rows in group(a3, "tag").items():
        if ({(r["source"], r["style"]) for r in rows} != set(itertools.product(SOURCES, STYLES))
                or len(rows) != 12 or any(float(r["bpp"]) >= CAP for r in rows)):
            continue
        a3_points.append(dict(tag=tag, rows=rows, bpp=statistics.mean(float(r["bpp"]) for r in rows)))
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True)
    colors = {VTM: "#2365b2", "mbt2018": "#167e62", "cheng2020-anchor": "#8056a8"}
    names = {VTM: "VTM 4:4:4", "mbt2018": "mbt2018", "cheng2020-anchor": "Cheng Anchor"}
    styles = {1.0: ("o", "-"), .75: ("s", "--"), .50: ("^", ":"), .25: ("D", "-.")}
    for ax, (metric, label) in zip(axes.flat, DISPLAY.items()):
        for (codec, scale), points in sorted(group(summaries, "codec", "scale").items(),
                                             key=lambda item: (item[0][0], -item[0][1])):
            points = sorted(points, key=lambda r: r["bpp"])
            marker, line = styles[scale]
            ax.plot([r["bpp"] for r in points], [r[metric] for r in points], color=colors[codec],
                    marker=marker, linestyle=line, ms=4,
                    label=f"{names[codec]} {'native' if scale == 1 else f'{scale:.2f}×'}")
        rd = sorted(a3_points, key=lambda p: p["bpp"])
        ax.plot([p["bpp"] for p in rd], [statistics.mean(float(r[metric]) for r in p["rows"]) for p in rd],
                color="#b42e38", marker="*", linewidth=2.2, label="A3 RD K=32768 (stylized)")
        ax.set_ylabel(label)
        ax.set_xlim(.015, CAP)
        ax.grid(alpha=.22)
    for ax in axes[-1]:
        ax.set_xlabel("Measured bits per original pixel")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .94), ncol=5, fontsize=8, frameon=False)
    fig.suptitle("Kodak | Native and spatially resampled codecs vs. A3")
    no_native = sorted({codec for codec in CODECS if not any(
        r["codec"] == codec and r["scale"] == 1 for r in summaries)})
    note = ""
    if no_native:
        names_missing = ", ".join(names[codec] for codec in no_native)
        note = f"\n{names_missing} native has no setting below 0.24 bpp on all three sources."
    fig.text(.055, .016, "Means cover the same three sources. A3 averages four rendering styles per source. "
             "The codecs reconstruct original photos." + note, fontsize=9)
    fig.tight_layout(rect=(0, .055, 1, .84))
    fig.savefig(HERE / "rate_quality_resampled_vs_a3.png", dpi=180)
    plt.close(fig)
    return a3_points, summaries


def budget_comparison(controls):
    rows = []
    metrics = ("psnr_db", "liqe", "qrealign", "topiq_nr", "dinov2")
    for source in sorted(SOURCES):
        native = next(r for r in controls if r["source"] == source and r["base_codec"] == VTM
                      and r["variant"] == "native" and r["setting"] == "qp51")
        target = next(r for r in controls if r["source"] == source and r["base_codec"] == VTM
                      and r["setting"] == "s0.50_qp42")
        eligible = [r for r in controls if r["source"] == source and r["base_codec"] == VTM
                    and r["variant"] == "resampled" and r["bpp"] <= .03]
        for role, r in (("native_qp51", native), ("s0.50_qp42", target),
                        *((f"best_resampled_{m}", max(eligible, key=lambda r: (r[m], -r["bpp"])))
                          for m in metrics)):
            rows.append(dict(source=source, role=role, setting=r["setting"], bpp=r["bpp"],
                             within_003=r["bpp"] <= .03, resampled_points_in_budget=len(eligible),
                             **{m: r[m] for m in metrics}))
    save("vtm_budget_003_comparison.csv", rows)
    return rows


def audit(controls):
    log = []
    for family, score_dir, input_path, expected in (
        ("native", HERE / "native-scoring/scores", HERE / "native_inventory.json", 30),
        ("resampled", HERE / "scores", HERE / "score_inventory.json", 75),
    ):
        inventory = json.loads(input_path.read_bytes())
        identity = ("source", "codec", "setting", "sha256", "bitstream_sha256")
        assert {tuple(r[k] for k in identity) for r in inventory} == {
            tuple(r[k] for k in identity) for r in controls if r["variant"] == family}
        pids = []
        receipts = []
        for name in (*NR, "fr", "lpips", "clip_i", "ms_ssim", "dists", "topiq_fr", "dinov2"):
            receipt = json.loads((score_dir / f"{name}.receipt.json").read_bytes())
            assert receipt["inventory_sha256"] == sha(input_path)
            assert receipt["applicable"] == receipt["scored"] == expected and receipt["missing"] == 0
            if name in NR:
                pids.append(receipt["pid"])
            receipts.append(f"{name}: PID={receipt['pid']} scored={expected}/{expected} "
                            f"inferences={receipt['inferences']} cache_hits={receipt['cache_hits']} missing=0")
        assert len(set(pids)) == 4
        log.append(f"{family} inventory sha256={sha(input_path)}")
        log.extend(receipts)
    count = len(controls)
    log.append(f"{count}/{count} complete packets; actual byte-based bpp verified; PNG dimensions and SHA-256 verified.")
    log.append(f"max_abs_bpp_error={max(r['bpp_check_abs_error'] for r in controls):.12g}")
    log.append("Resampled VTM and CompressAI original dimensions and packet framing verified.")
    (HERE / "verification.log").write_text("\n".join(log) + "\n", encoding="utf-8")


def report(controls, fronts, a3, summaries, budget):
    lines = ["# Kodak 空间重采样基线", "",
             "在 3 张固定 Kodak 原照上测量 75 个重采样点和 30 个原分辨率对照点。"
             "降采样与接收端升采样均使用 Pillow 双三次插值。码率包含完整文件开销，分母为原图像素数。", "",
             "| 编码器 | 重采样点数 | 缩放 <0.10 bpp | 原分辨率 <0.10 bpp | 缩放 <0.24 bpp | 缩放最低 bpp | 原分辨率最低 bpp |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for codec in sorted(CODECS):
        rows = [r for r in controls if r["base_codec"] == codec and r["variant"] == "resampled"]
        native = [r for r in controls if r["base_codec"] == codec and r["variant"] == "native"]
        lines.append(f"| {codec} | {len(rows)} | {sum(r['bpp'] < .10 for r in rows)} | "
                     f"{sum(r['bpp'] < .10 for r in native)} | {sum(r['bpp'] < CAP for r in rows)} | "
                     f"{min(r['bpp'] for r in rows):.5f} | {min(r['bpp'] for r in native):.5f} |")
    lines.extend(["", "## VTM 在 0.03 bpp 下的逐源比较", "",
                  "两点均低于或等于 0.03 bpp 时可在该预算内比较，实测码率仍有差异。"
                  "Δ 为 0.50× QP42 减去原分辨率 QP51。表中五项指标均为越高越好。", "",
                  "| 源图 | 0.50× QP42 实测 bpp | 原图 QP51 实测 bpp | 同预算内均可达 | ΔPSNR (dB) | ΔLIQE | ΔQ-ReAlign | ΔTOPIQ-NR | ΔDINOv2 |",
                  "|---|---:|---:|---|---:|---:|---:|---:|---:|"])
    for (source,), rows in group(budget, "source").items():
        native, target = rows[:2]
        delta = [target[m] - native[m] for m in ("psnr_db", "liqe", "qrealign", "topiq_nr", "dinov2")]
        ok = target["within_003"] and native["within_003"]
        lines.append(f"| {source} | {target['bpp']:.5f} | {native['bpp']:.5f} | {'是' if ok else '否'} | "
                     + " | ".join(f"{d:+.4f}" for d in delta) + " |")
    lines.append("")
    for (source,), rows in group(budget, "source").items():
        native, target, best_psnr, best_liqe, best_qre, best_topiq, best_dino = rows
        if target["within_003"] and native["within_003"]:
            positive_names = [m for m in DISPLAY if target[m] > native[m]]
            negative_names = [m for m in DISPLAY if target[m] < native[m]]
            tie_names = [m for m in DISPLAY if target[m] == native[m]]
            psnr_change = "上升" if target["psnr_db"] > native["psnr_db"] else (
                "下降" if target["psnr_db"] < native["psnr_db"] else "持平")
            signs = [f"{'、'.join(DISPLAY[m] for m in names)} {word}"
                     for names, word in ((positive_names, "上升"), (negative_names, "下降"),
                                         (tie_names, "持平")) if names]
            lines.append(f"- {source} 的指定两档均可达。缩放版 PSNR {psnr_change}，{'，'.join(signs)}。")
        else:
            outside = "、".join(r["setting"] for r in (native, target) if not r["within_003"])
            lines.append(f"- {source} 的 {outside} 超出 0.03 bpp。表中的差值来自两点实测，预算内有 "
                         f"{target['resampled_points_in_budget']} 个 VTM 缩放点可选。")
        lines.append(f"  预算内缩放组最高 PSNR 为 {best_psnr['psnr_db']:.2f} dB（{best_psnr['setting']}），"
                     f"最高 LIQE、Q-ReAlign、TOPIQ-NR、DINOv2 分别出现在 {best_liqe['setting']}、"
                     f"{best_qre['setting']}、{best_topiq['setting']}、{best_dino['setting']}。")
    lines.extend(["", "## 帕累托前沿与图表口径", "",
                  f"逐源逐编码器按 12 项指标分别求原生、缩放和合并前沿，输出 {len(fronts)} 条前沿记录。"
                  "两类距离 LPIPS、DISTS 取低值，其余指标取高值。所有候选实测 bpp 严格小于 0.24。", ""])
    lines.extend(["| 编码器 | 合并前沿含缩放点 | 合并前沿含原生点 |",
                  "|---|---:|---:|"])
    for codec in sorted(CODECS):
        combined = [r for r in fronts if r["frontier"] == "combined" and r["codec"] == codec]
        spatial_groups = {(r["source"], r["metric"]) for r in combined if r["variant"] == "resampled"}
        native_groups = {(r["source"], r["metric"]) for r in combined if r["variant"] == "native"}
        group_count = len({(r["source"], r["metric"]) for r in combined})
        lines.append(f"| {codec} | {len(spatial_groups)}/{group_count} | {len(native_groups)}/{group_count} |")
    lines.extend(["", "分母为该编码器具有合格候选点的源图与指标组合数。两种工作点可同时位于同一组合的合并前沿。", "",
                  f"曲线只汇总同一设置下 3 张源图均有记录且都低于 0.24 bpp 的点。"
                  f"常规编码器共有 {len(summaries)} 个三源均值点。A3 有 {len(a3)} 个完整档位，"
                  "先在每源 4 个风格等权汇总，再对 3 源等权。", "",
                  "Cheng Anchor 原分辨率在 kodim13 没有低于 0.24 bpp 的实测设定，"
                  "其余两张图的合格原生点均见逐源帕累托表。", "",
                  "VTM 和 CompressAI 重建 Kodak 原照。A3 根据已安装风格生成图像。"
                  "PSNR 和 DINOv2 使用原照作参考，会反映风格化造成的变化。"
                  "LIQE、Q-ReAlign、TOPIQ-NR 衡量各自的无参考画质信号，任务目标的差异仍需在读图时保留。"
                  "0.015 bpp 以下数据保留在逐点表和帕累托结果中。", "",
                  "- [逐点实测](measurements_resampled.csv)", "- [帕累托前沿](pareto_comparison_under_024.csv)",
                  "- [0.03 bpp 逐源对照](vtm_budget_003_comparison.csv)",
                  "- [码率画质曲线](rate_quality_resampled_vs_a3.png)", "- [验收日志](verification.log)"])
    (HERE / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    native = controls(HERE / "scored_native.csv", "native", 30)
    spatial = controls(HERE / "scored.csv", "resampled", 75)
    all_rows = native + spatial
    audit(all_rows)
    save("measurements_resampled.csv", spatial)
    fronts = pareto(all_rows)
    a3, summaries = plot(all_rows)
    budget = budget_comparison(all_rows)
    report(all_rows, fronts, a3, summaries, budget)


if __name__ == "__main__":
    main()
