"""Join the frozen four- and eight-rate grids and compute paired, source-level statistics."""
import argparse
from collections import defaultdict
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

import fr_r03_io as io

DRAWS = np.random.default_rng(io.SEED).integers(0, 24, (10000, 24))
PAIR_METRICS = (io.CONTENT, io.STYLE, io.JOINT, "dino_mix", "lpips_cpu")
ORDER_METRICS = (*PAIR_METRICS, "official_topiq_nr_cpu", io.NR)


def stats(source_means):
    v = np.asarray(source_means, dtype=np.float64)
    io.require(v.shape == (24,) and np.isfinite(v).all(), "Expected 24 finite source means")
    lo, hi = np.quantile(v[DRAWS].mean(axis=1), [0.025, 0.975])
    return dict(mean=float(v.mean()), std=float(v.std(ddof=1)), ci95_low=float(lo), ci95_high=float(hi))


def benchmark_inputs(a6, root):
    """Resolve the exact configurations selected in the published budget frontier."""
    frontier_path = a6 / "benchmark_005_to_220_frontiers.csv"
    frontier = io.read_csv(frontier_path)
    codecs = ("A3", "vtm_yuv444", "mbt2018", "cheng2020-anchor")
    budgets = {float(r["budget"]) for r in frontier}
    io.require(
        len(frontier) == 44
        and len(budgets) == 11
        and {(float(r["budget"]), r["codec"]) for r in frontier} == set(product(budgets, codecs)),
        "Incomplete common-budget frontier",
    )
    selected = {(r["codec"], r["variant"], r["setting"]) for r in frontier if r["codec"] != "A3"}
    a5 = root / "results/A5/kodak24-pareto-8rate"
    manifests = {
        "a6_ultralow": a6 / "baselines/baselines_ultralow_scored.csv",
        "a5_resampled": a5 / "extension_scored.csv",
        "resampled": root
        / "results/A2-codec-demo/baselines-resampled-kodak24/measurements_resampled_kodak24.csv",
    }
    missing = [str(p) for p in manifests.values() if not p.is_file()]
    if missing:
        return dict(status="unavailable", missing=missing)
    inventory = {}
    for variant, path in manifests.items():
        for r in io.read_csv(path):
            key = (r["base_codec"], variant, r["setting"])
            if key not in selected:
                continue
            name = r["image"]
            if variant == "a6_ultralow":
                family = "vtm" if key[0] == "vtm_yuv444" else "learned"
                name = f"{family}-streams-and-reconstructions.zip!/{name}"
                folder = a6 / "baselines"
            else:
                folder = a5 if variant == "a5_resampled" else root
            src = r["source"]
            io.require((*key, src) not in inventory, f"Duplicate baseline: {key}, {src}")
            p = folder / name.partition("!/")[0]
            if not p.is_file():
                missing.append(str(p))
            inventory[(*key, src)] = dict(
                folder=folder,
                path=name,
                sha256=r["sha256"],
                reference_sha256=r["reference_sha256"],
                bpp=float(r["bpp"]),
            )
    if missing:
        return dict(status="unavailable", missing=sorted(set(missing)))
    io.require(
        set(inventory) == {(*key, src) for key in selected for src in io.SOURCES},
        "Baseline manifest lacks a selected source or setting",
    )
    for r in frontier:
        io.require(
            r["coverage_full"].lower() == "true" and int(r["coverage_sources"]) == 24,
            f"Incomplete budget coverage: {r}",
        )
        if r["codec"] == "A3":
            continue
        key = (r["codec"], r["variant"], r["setting"])
        bpp = [inventory[(*key, s)]["bpp"] for s in io.SOURCES]
        io.require(
            max(bpp) <= float(r["budget"]) + 1e-12
            and abs(np.mean(bpp) - float(r["actual_bpp_mean"])) <= 1e-10
            and abs(max(bpp) - float(r["actual_bpp_max"])) <= 1e-10,
            f"Frontier rate mismatch: {key}",
        )
    return dict(
        status="available", inventory=inventory, manifests={k: io.sha(p) for k, p in manifests.items()}
    )


def score_benchmarks(plan, scorer, store, ref_pyramids, batch_size, ref_shas):
    inventory = plan["inventory"]
    settings = sorted({k[:3] for k in inventory})
    records = []
    for src in io.SOURCES:
        for start in range(0, len(settings), batch_size):
            keys = settings[start : start + batch_size]
            items = [inventory[(*k, src)] for k in keys]
            io.require(
                all(im["reference_sha256"] == ref_shas[src] for im in items),
                f"Baseline reference differs: {src}",
            )
            targets = [store.rgb(im["folder"], im["path"], im["sha256"]) for im in items]
            values = scorer.head(scorer.features(targets, ref_pyramids[src])).cpu().numpy()
            io.require(
                np.isfinite(values).all() and ((0 <= values) & (values <= 1)).all(),
                "Invalid baseline content score",
            )
            for (codec, variant, setting), im, value in zip(keys, items, values, strict=True):
                records.append(
                    dict(
                        source=src,
                        codec=codec,
                        variant=variant,
                        setting=setting,
                        image_sha256=im["sha256"],
                        content=float(value),
                    )
                )
    return dict(
        status="scored",
        configurations=len(settings),
        images=len(records),
        manifests_sha256=plan["manifests"],
        records=records,
    )


def merge(a6, archive, out):
    hist, manifest, points, ref_shas = io.input_maps(a6, archive)
    low = io.grid(io.read_csv(out / io.LOW), io.TAGS[:4])
    rows = []
    for src, tag, style in product(io.SOURCES, io.TAGS, io.STYLES):
        k = src, tag, style
        old = tag in io.TAGS[4:]
        r = hist[k] if old else low[k]
        bg = hist[k] if old else points[k]
        image = r["image"] if old else manifest[k]["path"]
        require_same = (
            "image_sha256",
            "reference_sha256",
            "installed_bpp",
            "first_use_bpp",
            io.NR,
            *io.NR_COLS,
        )
        if not old:
            io.require(
                all(r[c] == bg[c] for c in require_same[:2])
                and all(float(r[c]) == float(bg[c]) for c in require_same[2:])
                and r["image_path"] == image,
                f"A6 companion values do not match: {k}",
            )
        io.require(r["reference_sha256"] == ref_shas[src], f"Reference changed: {k}")
        row = dict(
            id=f"{src}-{tag}/{style}",
            source=src,
            style=style,
            tag=tag,
            image_path=image,
            image_sha256=r["image_sha256"],
            reference_sha256=ref_shas[src],
        )
        fields = [
            "installed_bpp",
            "first_use_bpp",
            io.STYLE,
            io.CONTENT,
            io.JOINT,
            io.NR,
            *io.FR_COLS,
            *io.JOINT_COLS,
            *io.NR_COLS,
        ]
        row.update((c, float(r[c])) for c in fields)
        row[io.HINGE] = row[io.STYLE] - row[io.JOINT]
        row.update((c, float(bg[c])) for c in io.BACKGROUND if c != "csd_top1")
        row["csd_top1"] = float(int(bg["target_rank_cpu"]) == 1) if old else float(bg["csd_top1"])
        rows.append(row)
    io.selectivity(rows)
    for r in rows:
        k = io.key(r)
        if k in low:
            for c in (io.FS, io.JS, io.NS):
                io.require(abs(float(low[k][c]) - r[c]) <= 1e-12, f"Selectivity differs: {k} {c}")
            io.require(abs(r[io.NS] - float(points[k][io.NS])) <= 1e-12, f"A6 NR selectivity differs: {k}")
    io.grid(rows, io.TAGS)
    io.check_scores(rows)
    return rows


def metric_cube(rows, metric):
    # merge() orders the axes explicitly, so all differences use exactly matched source/style pairs.
    return np.array([r[metric] for r in rows], dtype=np.float64).reshape(24, 12, 10)


def summarize(rows):
    metrics = ["installed_bpp", "first_use_bpp", *io.SCALARS, *io.BACKGROUND]
    cubes = {m: metric_cube(rows, m) for m in metrics}
    summaries = []
    for t, tag in enumerate(io.TAGS):
        r = dict(
            tag=tag,
            sources=24,
            styles=10,
            images=240,
            selectivity_pairs=2160,
            bootstrap_draws=10000,
            seed=io.SEED,
        )
        for m, cube in cubes.items():
            r.update({f"{m}_{k}": v for k, v in stats(cube[:, t, :].mean(axis=1)).items()})
        summaries.append(r)
    paired = []
    for left, right in io.RATE_PAIRS:
        for m in PAIR_METRICS:
            diff = cubes[m][:, io.TAGS.index(left)] - cubes[m][:, io.TAGS.index(right)]
            quality = -diff if m == "lpips_cpu" else diff
            paired.append(
                dict(
                    left=left,
                    right=right,
                    metric=m,
                    n_pairs=diff.size,
                    direction="lower" if m == "lpips_cpu" else "higher",
                    **stats(diff.mean(axis=1)),
                    wins=int((quality > 0).sum()),
                    ties=int((quality == 0).sum()),
                    losses=int((quality < 0).sum()),
                )
            )
    monotone = []
    for label, count in (("full_12", 12), ("R_text_to_R015", 5)):
        pairs = list(combinations(range(count), 2))
        for m in ORDER_METRICS:
            diffs = np.stack([cubes[m][:, high] - cubes[m][:, low] for low, high in pairs], axis=1)
            quality = -diffs if m == "lpips_cpu" else diffs
            wins, ties, losses = (int(f.sum()) for f in (quality > 0, quality == 0, quality < 0))
            monotone.append(
                dict(
                    scope=label,
                    metric=m,
                    rates=count,
                    n_pairs=quality.size,
                    wins=wins,
                    ties=ties,
                    losses=losses,
                    direction="lower" if m == "lpips_cpu" else "higher",
                    **stats((quality > 0).mean(axis=(1, 2))),
                )
            )
    by_style = []
    nodes = ((0, 1), (1, 4), (4, 11), (0, 11))
    for j, style in enumerate(io.STYLES):
        for t, tag in enumerate(io.TAGS):
            r = dict(style=style, tag=tag, sources=24)
            for m in (io.STYLE, io.CONTENT, io.JOINT, io.HINGE, io.FS, io.JS):
                r.update({f"{m}_{name}": v for name, v in stats(cubes[m][:, t, j]).items()})
            r["hinge_activation_rate"] = float((cubes[io.HINGE][:, t, j] > 0).mean())
            for m in (io.STYLE, io.CONTENT, io.JOINT):
                for a, b in nodes:
                    r[f"{m}_{io.TAGS[b]}_minus_{io.TAGS[a]}"] = float(
                        (cubes[m][:, b, j] - cubes[m][:, a, j]).mean()
                    )
            by_style.append(r)
    return summaries, paired, by_style, monotone


def alignment(summary, a6):
    original = {r["tag"]: r for r in io.read_csv(a6 / "summary_12rate_full_spectrum.csv")}
    io.require(len(original) == 12 and {r["tag"] for r in summary} == set(original), "Summary tags differ")
    return {
        m: max(abs(float(r[m]) - float(original[r["tag"]][m])) for r in summary)
        for m in ("installed_bpp_mean", io.NR + "_mean", "dino_mix_mean")
    }


def benchmark_table(a6, records, summary):
    settings = defaultdict(dict)
    for r in records:
        setting = (r["codec"], r["variant"], r["setting"])
        group = settings[setting]
        io.require(r["source"] not in group, f"Duplicate baseline {setting}/{r['source']}")
        group[r["source"]] = r["content"]
    a3 = {r["tag"]: r for r in summary}
    output = []
    for r in io.read_csv(a6 / "benchmark_005_to_220_frontiers.csv"):
        if r["codec"] == "A3":
            values = {
                k: a3[r["setting"]][io.CONTENT + "_" + k] for k in ("mean", "std", "ci95_low", "ci95_high")
            }
            io.require(
                abs(float(r["actual_bpp_mean"]) - a3[r["setting"]]["installed_bpp_mean"]) < 1e-8,
                "Frontier A3 setting does not match its source grid",
            )
        else:
            group = settings[(r["codec"], r["variant"], r["setting"])]
            io.require(set(group) == set(io.SOURCES), "Incomplete baseline scores")
            values = stats([group[s] for s in io.SOURCES])
        output.append(
            dict(
                budget=r["budget"],
                codec=r["codec"],
                variant=r["variant"],
                setting=r["setting"],
                selected_by=r["selected_by"],
                sources=24,
                actual_bpp_mean=r["actual_bpp_mean"],
                actual_bpp_max=r["actual_bpp_max"],
                **{io.CONTENT + "_" + k: v for k, v in values.items()},
            )
        )
    return output


def md_table(headers, rows):
    def cells(values):
        return "| " + " | ".join(map(str, values)) + " |"

    return "\n".join([cells(headers), cells(["---"] * len(headers)), *(cells(r) for r in rows)])


def interval(record):
    return f"{record['mean']:+.6f} [{record['ci95_low']:+.6f}, {record['ci95_high']:+.6f}]"


def report_tables(summary, paired, mono, bench):
    metrics = ("installed_bpp", io.CONTENT, io.STYLE, io.JOINT, io.HINGE, io.FS, io.JS)
    rates = [
        [
            r["tag"],
            *(f"{float(r[m+'_mean']):.6f}" for m in metrics[:5]),
            *(f"{100*float(r[m+'_mean']):.2f}%" for m in metrics[5:]),
        ]
        for r in summary
    ]
    changes = {(r["left"], r["right"], r["metric"]): r for r in paired}
    pairs = [
        [f"{a} − {b}", *(interval(changes[a, b, m]) for m in (io.CONTENT, io.STYLE, io.JOINT))]
        for a, b in io.RATE_PAIRS
    ]
    labels = {
        io.CONTENT: "FR 内容头",
        io.STYLE: "FR 纯风格头",
        io.JOINT: "FR 联合分",
        "dino_mix": "DINOv2-Spatial",
        "lpips_cpu": "LPIPS（低优）",
        "official_topiq_nr_cpu": "官方 TOPIQ-NR",
        io.NR: "NR R03 风格分",
    }
    order = {(r["scope"], r["metric"]): r for r in mono}

    def percent_ci(r):
        return f"{100*r['mean']:.2f}% [{100*r['ci95_low']:.2f}, {100*r['ci95_high']:.2f}]"

    ranking = [
        [name, percent_ci(order["full_12", m]), percent_ci(order["R_text_to_R015", m])]
        for m, name in labels.items()
    ]
    tables = dict(
        rates=md_table(["档位", "实测 bpp", "FR 内容", "FR 纯风格", "FR 联合", "铰链扣分", "纯风格选择率", "联合选择率"], rates),
        pairs=md_table(["左档 − 右档", "FR 内容分差 [95% CI]", "FR 纯风格分差 [95% CI]", "FR 联合分差 [95% CI]"], pairs),
        order=md_table(["指标", "十二档占优率 [95% CI，%]", "R_text 至 R015 占优率 [95% CI，%]"], ranking),
    )
    if bench:
        values = {(float(r["budget"]), r["codec"]): float(r[io.CONTENT + "_mean"]) for r in bench}
        families = ("A3", "vtm_yuv444", "mbt2018", "cheng2020-anchor")
        tables["bench"] = md_table(
            ["共同预算（bpp）", "A3", "VTM 4:4:4", "MBT2018", "Cheng2020 Anchor"],
            [[f"{b:g}", *(f"{values[b,c]:.6f}" for c in families)] for b in sorted({k[0] for k in values})],
        )
    return tables


def write_report(a6, out, receipt, tables):
    summary, paired, mono, rows = (tables[k] for k in (io.SUMMARY, io.GAINS, io.MONO, io.FULL))
    tab = report_tables(summary, paired, mono, tables.get(io.BENCH))
    rates = {r["tag"]: r for r in summary}
    gains = {(r["left"], r["right"], r["metric"]): r for r in paired}
    styles = {(r["style"], r["tag"]): r for r in tables[io.BY_STYLE]}
    phase = json.loads((out / "phase0_regression_check.json").read_bytes())
    first = gains["R005", "R_text", io.CONTENT]
    small = gains["R010", "R015", io.CONTENT]
    sh = gains["R010", "R015", io.STYLE]
    lp = gains["R010", "R015", "lpips_cpu"]
    wide = gains["R220", "R_text", io.CONTENT]
    reduction = 100 * (1 - rates["R010"]["installed_bpp_mean"] / rates["R015"]["installed_bpp_mean"])
    corr = np.corrcoef([r[io.STYLE] for r in rows], [r[io.JOINT] for r in rows])[0, 1]
    payload = [
        int(r["rans_payload_bytes"]) for r in io.read_csv(a6 / "packet_audit_a3r4.csv") if r["tag"] == "R005"
    ]
    io.require(len(payload) == 24, "Expected one audited R005 payload per source")
    order = {r["metric"]: r for r in mono if r["scope"] == "full_12"}
    before = f"{io.CONTENT}_R005_minus_R_text"
    end = f"{io.STYLE}_R220_minus_R_text"
    phase_fr = phase["fr"]
    overlap = (
        f"R015 的 {phase_fr['images']} 张归档图复核 {phase_fr['scalars']} 个 FR 分量，最大绝对误差 "
        f"{phase_fr['max_abs_diff']:.3g}。"
        if phase_fr["images"]
        else "当前挂载未提供 R015 原图。"
    )
    sections = [
        "# Kodak24 十二档冻结 Style-TOPIQ-FR R03 评价",
        f"纯文本档加入平均 {np.mean(payload):g} B 的 rANS 内容载荷后，R005 的 FR 内容分平均变化 {interval(first)}，"
        f"24 源配对置信区间跨过零。跨越整个码率范围时，R220 相对纯文本的内容增量为 {interval(wide)}。"
        f"这两项对照分别回答首次加入内容向量的效果和整个码率范围的内容响应。",
        "## 十二档均值",
        "每档含 24 源 × 10 种风格。实测安装码率计入当次发送的完整码包。R_text 仍携带文本和封装。"
        "首次使用的码率另见逐图表的 `first_use_bpp`。纯风格分取目标画像对应分量，内容分由接收图与原照的 35 维 F0 特征预测，联合分由同一次前向的单边铰链给出。",
        tab["rates"],
        f"十二档共 2,880 张接收图，纯风格与联合分的逐图 Pearson 相关为 {corr:.6f}。内容头在 R160 的均值为 "
        f"{rates['R160'][io.CONTENT+'_mean']:.6f}，到 R220 为 {rates['R220'][io.CONTENT+'_mean']:.6f}。"
        "更高码率时内容曲线趋于平缓。[十二档统计与置信区间](summary_12rate_fr_r03.csv) · "
        "[完整逐图预测](kodak24_12rate_fr_r03_points.csv) · [新增四档原始预测](a3_ultralow_fr_r03_points.csv)",
        "## 同源、同风格配对增量",
        "差值均为左档减右档。每行含 240 个匹配图对。先在源内平均十种风格，随后对 24 个源有放回配对重采样 10,000 次，"
        "种子为 20261208，区间取第 2.5 和 97.5 百分位。各档标准差按 24 个源级均值计算，分母为 23。",
        tab["pairs"],
        f"- **首次加入内容向量。** R005 各源码包的实测 rANS 载荷为 {min(payload)}–{max(payload)} B。"
        f"FR 内容分在 {first['wins']} 对中升高、{first['ties']} 对持平、{first['losses']} 对降低。"
        f"DINOv2-Spatial 同一对照的差值为 {interval(gains['R005','R_text','dino_mix'])}。两个指标的区间均跨零。\n"
        f"- **R010 与 R015。** R010 实测少用 {reduction:.2f}% 的安装码率，FR 内容和纯风格分差分别为 "
        f"{small['mean']:+.6f} 和 {sh['mean']:+.6f}，两个区间均跨零。实验未预设等效界值。"
        f"LPIPS 原始距离变化 {interval(lp)}，较低码率的平均感知距离略大。\n"
        "- **计数方向。** 配对 CSV 保留原指标差值。LPIPS 的胜数记距离更小的图，其余指标的胜数记分数更高的图。"
        "[六组配对的五项指标与胜平负](paired_gains_fr_r03_ultralow.csv)",
        "## 跨码率与跨风格",
        "对同一源与同一风格，枚举每一对高低档。十二档共 15,840 对，四个新档加边界 R015 共 2,400 对。" "下表给出高档严格占优的比例，平局计入分母。LPIPS 以距离较小为优。",
        tab["order"],
        "跨风格选择率在同源同档的十张图之间计算。每个目标画像用同一个预测头比较目标图与另九张图，胜计 1、平计 0.5，"
        "每档共 2,160 对。铰链激活率为目标纯风格分严格高于其联合分的比例。"
        "[跨码率计数与区间](fr_r03_monotonicity_12rate.csv) · [逐风格均值、关键档位净增量与激活率](fr_r03_by_style_12rate.csv)",
        "## 图件解读",
        f"1. 内容头在十二档的高档占优率为 {100*order[io.CONTENT]['mean']:.2f}%，DINOv2-Spatial 为 "
        f"{100*order['dino_mix']['mean']:.2f}%。主图同时展示纯风格、联合、选择率和平均铰链扣分。"
        f"[全谱总览 PDF]({io.FIGS[0]}.pdf) · [PNG]({io.FIGS[0]}.png)\n"
        f"2. 四个新增档的内容均值落在 {min(r[io.CONTENT+'_mean'] for r in summary[:4]):.4f}–"
        f"{max(r[io.CONTENT+'_mean'] for r in summary[:4]):.4f}。图中可分别查看 FR 风格、FR 内容、NR 风格和 CSD 命中率。"
        f"[十二档目标评价 PDF]({io.FIGS[1]}.pdf) · [PNG]({io.FIGS[1]}.png)\n"
        f"3. 加入 R005 载荷后，LEGO 的内容分平均变化 {styles['LEGO','R005'][before]:+.4f}，3D Chibi 为 "
        f"{styles['3D_Chibi','R005'][before]:+.4f}。逐风格轨迹用于描述样本均值。森林图中的 −LPIPS 已统一为改善方向。"
        f"[配对增量与轨迹 PDF]({io.FIGS[2]}.pdf) · [PNG]({io.FIGS[2]}.png)\n"
        f"4. R220 相对纯文本的纯风格分在 Oil Painting 上变化 {styles['Oil_Painting','R220'][end]:+.4f}，"
        f"在 Line 和 Vector 上分别变化 {styles['Line','R220'][end]:+.4f}、{styles['Vector','R220'][end]:+.4f}。"
        f"[逐风格热力图 PDF]({io.FIGS[3]}.pdf) · [PNG]({io.FIGS[3]}.png)",
    ]
    b = receipt["baseline"]
    if b["status"] == "scored":
        at_budget = {
            (float(r["budget"]), r["codec"]): float(r[io.CONTENT + "_mean"]) for r in tables[io.BENCH]
        }
        conventional = ("vtm_yuv444", "mbt2018", "cheng2020-anchor")
        low_scores = [at_budget[0.005, codec] for codec in conventional]
        middle_scores = [at_budget[0.055, codec] for codec in conventional]
        sections.extend(
            [
                "## 共同预算下的编码器内容分",
                f"沿用原 DINOv2-Spatial 前沿的 11 个预算与逐家族设置。三个常规编码器共 {b['configurations']} 个去重设置、"
                f"{b['images']} 张原照重建图，均只运行 KonIQ 特征提取和冻结内容头。每个设置的 24 源全部达标。"
                "A3 每源平均十张风格接收图，常规编码器每源使用一张重建图。分数比较两类输出各自对原照的内容保留。",
                tab["bench"],
                f"在 0.005 bpp 预算下，A3 的均值为 {at_budget[0.005,'A3']:.4f}，三个常规编码器为 "
                f"{min(low_scores):.4f}–{max(low_scores):.4f}。到 0.055 bpp，A3 为 {at_budget[0.055,'A3']:.4f}，"
                f"常规重建为 {min(middle_scores):.4f}–{max(middle_scores):.4f}。这些数值描述各预算的样本均值。",
                f"[各设置与置信区间]({io.BENCH}) · [预算对照 PDF]({io.BENCH_FIG}.pdf) · [PNG]({io.BENCH_FIG}.png)",
            ]
        )
    else:
        sections.extend(["## 常规编码器对照", "当前挂载缺少完整重建图，缺项已列入推理回执。"])
    sections.extend(
        [
            "## 冻结协议与复现",
            f"含冻结清单在内的六个文件和三项标定摘要均已核对。推理使用 {receipt['environment']['device_name']}、FP32、关闭 TF32，"
            f"仅计算 intact。执行前已校验 960 张图和 24 张原照。40 张 A6 锚点的 400 个 NR 分量最大绝对误差为 "
            f"{phase['nr']['max_abs_diff']:.3g}。{overlap}全量 NR 复算误差见回执，拼表沿用冻结 NR 列。"
            "历史开发门禁状态保存在清单中，本轮未触发训练或渲染。[回归明细](phase0_regression_check.json) · "
            "[环境、权重、输入与输出哈希](inference_receipt.json) · [自动验收](verification.log)",
            "在完整源码检出与项目依赖环境中，从本目录运行以下命令。`A4_ROOT` 为含 `results/A4` 的冻结根目录，"
            "`WEIGHTS` 含官方 KonIQ 权重，`A3_R015_ROOT` 含历史 `results/render/out`。"
            "使用 Git 原始字节恢复冻结 JSON。权重可通过项目 A4 发布清单按 SHA-256 恢复。"
            "数据与代码分开挂载时，可用 `--repo`、`--a6`、`--archive`、`--reference-dir` 与 `--baseline-root` 指定对应输入。"
            "推理脚本与验收脚本接受各自 `--help` 所列参数。[A4 权重恢复说明](../../../A4/release/README.md)",
            '```sh\npython -B score_fr_r03_ultralow.py --artifact-root "$A4_ROOT" --weight-dir "$WEIGHTS" --anchor-dir "$A3_R015_ROOT" --device cuda:0\n'
            "python -B aggregate_fr_r03_12rate.py\npython -B plot_fr_r03_12rate.py\n"
            'python -B verify_fr_r03_ultralow.py --artifact-root "$A4_ROOT" --weight-dir "$WEIGHTS" --anchor-dir "$A3_R015_ROOT"\n```',
        ]
    )
    io.write_bytes(out / "README.md", ("\n\n".join(sections) + "\n").encode("utf-8"))


def main(a6, archive, out):
    receipt = json.loads((out / "inference_receipt.json").read_bytes())
    for n in (io.LOW, "phase0_regression_check.json"):
        io.require(io.sha(out / n) == receipt["outputs_sha256"][n], f"Inference output changed: {n}")
    rows = merge(a6, archive, out)
    summary, paired, styles, mono = summarize(rows)
    errors = alignment(summary, a6)
    io.require(max(errors.values()) <= 1e-8, f"Frozen A6 summary differs: {errors}")
    tables = {io.FULL: rows, io.SUMMARY: summary, io.GAINS: paired, io.BY_STYLE: styles, io.MONO: mono}
    if receipt["baseline"]["status"] == "scored":
        tables[io.BENCH] = benchmark_table(a6, receipt["baseline"]["records"], summary)
    for name, records in tables.items():
        io.write_csv(out / name, records)
    write_report(a6, out, receipt, tables)
    receipt["analysis_outputs_sha256"] = {n: io.sha(out / n) for n in tables}
    receipt["analysis_outputs_sha256"]["README.md"] = io.sha(out / "README.md")
    io.write_json(out / "inference_receipt.json", receipt)
    print({n: len(records) for n, records in tables.items()}, "alignment", errors)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--a6", type=Path, default=io.HERE.parent)
    p.add_argument("--archive", type=Path, default=io.REPO / io.ARCHIVE_REL)
    p.add_argument("--out", type=Path, default=io.HERE)
    args = p.parse_args()
    main(args.a6, args.archive, args.out)
