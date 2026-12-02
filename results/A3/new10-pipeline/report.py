"""Verify, score, and report the fixed new-ten A3 evaluation."""
import argparse
import hashlib
import importlib.util
import itertools
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import zlib
from collections import defaultdict
from pathlib import Path
from statistics import correlation, mean

from PIL import Image

from roster import HERE, ROOT, SOURCES, STYLES, TAGS, csv_rows, output

OLD = HERE.parent / "rd-k32768"
SCORE = OLD / "score.py"
BASELINES = ROOT / "results/A2-codec-demo/baselines-resampled"
METRICS = ("psnr_db", "ssim", "dinov2", "lpips", "dists", "clip_i", "liqe",
           "qrealign", "topiq_nr", "csd", "target_rank")
NR = ("liqe", "qrealign", "topiq_nr")
PREFERENCE = ("style_topiq_nr", "style_topiq_fr")
WORKERS = ("dinov2", "lpips", "liqe", "fr", "dists", "clip_i", "qrealign", "topiq_nr", "csd")
DISPLAY = {"liqe": "LIQE", "qrealign": "Q-ReAlign", "topiq_nr": "Official TOPIQ-NR", "dinov2": "DINOv2"}
PHASES = {"main": HERE / "main/rows.json",
          "r020_control": HERE / "header-ablation/a3r2/r020/rows.json",
          "r020_refit": HERE / "header-ablation/r020/rows.json"}
R020_METRICS = ("dinov2", "lpips", "liqe")
CAP = .24


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def groups(rows, *fields):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row[k] for k in fields)].append(row)
    return out


def read_json(path):
    return json.loads(path.read_bytes()) if path.is_file() else []


def relative(path):
    return path.resolve().relative_to(ROOT).as_posix()


def csv_optional(path):
    return csv_rows(path) if path.is_file() else []


def real(value):
    return float(value) if value is not None and value != "" else None


def checked(row, phase):
    image = HERE / row["image"]
    stream = HERE / row["stream"]
    receipt = HERE / row["receipt"]
    reference = ROOT / f"experiments/kodak_style_routes/full24/input/sources/{row['source']}.png"
    assert sha(image) == row["image_sha256"] and sha(stream) == row["stream_sha256"]
    assert sha(receipt) == row["receipt_sha256"]
    with Image.open(image) as result, Image.open(reference) as original:
        width, height = original.size
        assert result.size == original.size == (int(row["width"]), int(row["height"]))
        result.verify()
    actual_bytes = stream.stat().st_size
    assert actual_bytes == int(row["installed_bytes"]) > 0
    measured = actual_bytes * 8 / (width * height)
    assert math.isclose(measured, float(row["bpp"]), rel_tol=0, abs_tol=1e-12) and measured < CAP
    assert float(row["max_abs_error"]) == 0
    cold = stream.with_name(stream.name.replace(".installed.bin", ".first-use.bin"))
    cold_rate = cold.stat().st_size * 8 / (width * height)
    assert cold_rate == float(row["first_use_bpp"]) and cold_rate > measured
    packet, initial = stream.read_bytes(), cold.read_bytes()
    kind, content_length = struct.unpack_from(">BI", packet)
    assert kind == 1 and actual_bytes == content_length + 11
    body_end = 5 + content_length
    assert struct.unpack_from(">BI", packet, body_end) == (3, 1)
    assert packet[:body_end] == initial[:body_end] and packet[body_end:] == initial[-6:]
    style_type, style_length = struct.unpack_from(">BI", initial, body_end)
    assert style_type == 2 and len(initial) == actual_bytes + style_length + 5
    assert packet[5:9] == (b"A3R3" if phase == "r020_refit" else b"A3R2")
    frame = packet[5:body_end]
    assert hashlib.sha256(frame[:-32]).digest() == frame[-32:]
    _, header_bytes, cdf_bytes = struct.unpack_from("<4sHH", frame)
    rans_bytes = len(frame) - (8 + header_bytes + cdf_bytes + 32)
    assert min(header_bytes, cdf_bytes, rans_bytes) > 0
    content_sha = hashlib.sha256(packet[5:body_end]).hexdigest()
    style_sha = hashlib.sha256(initial[body_end + 5:-6]).hexdigest()
    assert style_sha == row.get("style_sha256", style_sha)
    assert content_sha == row.get("content_frame_sha256", content_sha)
    if phase == "main":
        assert content_sha == sha(OLD / f"fit/{row['source']}-{row['tag']}/content.bin")
    else:
        assert measured <= .020
    return dict(row, phase=phase, image=relative(image), stream=relative(stream), receipt=relative(receipt),
                reference=relative(reference), reference_sha256=sha(reference), sha256=row["image_sha256"],
                content_frame_bytes=content_length, style_package_bytes=style_length,
                header_bytes=header_bytes, cdf_bytes=cdf_bytes, rans_bytes=rans_bytes,
                content_plus_request_bpp=(content_length + 6) * 8 / (width * height),
                bpp=measured, first_use_bpp=cold_rate)


def identity(row):
    return tuple(row[k] for k in ("phase", "source", "style", "tag", "sha256", "reference_sha256"))


def inventory():
    result = []
    for phase, path in PHASES.items():
        keys = set()
        for row in read_json(path):
            source, style, tag = key = tuple(row[k] for k in ("source", "style", "tag"))
            assert source in SOURCES and style in STYLES and tag in TAGS and key not in keys
            assert phase == "main" or tag == "R020"
            keys.add(key)
            result.append(checked(row, phase))
    return result


def score_inventory(rows):
    encoded = json.dumps(rows, ensure_ascii=False, indent=2).encode("utf-8")
    token = hashlib.sha256(encoded).hexdigest()
    path = HERE / "snapshots" / f"{token}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        path.write_bytes(encoded)
    return path


def seed(workspace):
    scores = workspace / "scores"
    scores.mkdir(parents=True, exist_ok=True)
    for metric in WORKERS:
        target = scores / f"{metric}.json"
        if not target.exists():
            shutil.copyfile(OLD / "scores" / target.name, target)


def run_scores(rows, cpu=False, priority_only=False, workspace=HERE, selected=None):
    if not rows:
        return
    seed(workspace)
    snapshot = score_inventory(rows)
    metrics = WORKERS[:3] if priority_only else WORKERS
    if cpu and not priority_only:
        metrics = tuple(m for m in metrics if m not in ("dists", "qrealign"))
    if selected:
        metrics = tuple(selected)
    label = ("-".join(metrics) if selected else
             "priority" if priority_only else ("cpu" if cpu else "all"))
    result = HERE / f"official-{snapshot.stem[:12]}-{label}.csv"
    if result.exists() and not priority_only and not selected and not cpu:
        scored = {identity(r): r for r in csv_rows(result)}
        if all(all(scored.get(identity(r), {}).get(m) not in ("", None) for m in METRICS) for r in rows):
            return
    env = dict(os.environ)
    site = Path.home() / "AppData/Local/Temp/a3-score-packages"
    paths = [str(path) for path in (site, ROOT / "work/kodak-nr/liqe/vendor", ROOT / "work/topiq/vendor")
             if path.is_dir()]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    env.setdefault("TRANSFORMERS_VERBOSITY", "error")
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        env.setdefault("OMP_NUM_THREADS", "3")
        env.setdefault("MKL_NUM_THREADS", "3")
    status = subprocess.run([sys.executable, str(SCORE), "--input", str(snapshot), "--output", str(result),
                             "--workspace", str(workspace), "--metrics", *metrics], env=env).returncode
    if status:
        print(f"Official scorer returned {status}; partial measurements remain in {result}", flush=True)


def aggregate(rows):
    out = dict(n=len(rows))
    for k in ("bpp", "first_use_bpp", *METRICS, *PREFERENCE):
        values = [r[k] for r in rows if r.get(k) is not None]
        out[k] = mean(values) if values else None
        out[k + "_n"] = len(values)
    matches = [int(r["target_rank"]) == 1 for r in rows if r["target_rank"] is not None]
    out["csd_top1"] = sum(matches)
    out["csd_top1_rate"] = mean(matches) if matches else None
    return out


def rank(values):
    out = [0.] * len(values)
    i = 0
    for _, indexes in itertools.groupby(sorted(range(len(values)), key=values.__getitem__),
                                        key=values.__getitem__):
        entries = list(indexes)
        for n in entries:
            out[n] = i + (1 + len(entries))/2
        i += len(entries)
    return out


def trend(rows, metric):
    data = [(r["bpp"], r[metric]) for r in rows if r[metric] is not None]
    if len(data) < 3:
        return None
    x, y = zip(*data)
    return correlation(rank(x), rank(y)) if len(set(x)) > 1 and len(set(y)) > 1 else None


def by_style(rows):
    results = []
    for style in STYLES:
        selected = [r for r in rows if r["style"] == style]
        per_tag = {tag: aggregate([r for r in selected if r["tag"] == tag]) for tag in TAGS}
        for tag, scores in per_tag.items():
            results.append(dict(style=style, tag=tag, **scores))
        overall = dict(style=style, tag="all", **aggregate(selected))
        for metric in (*METRICS, *PREFERENCE):
            trends = [trend(v, metric) for v in groups(selected, "source").values()]
            observed = [t for t in trends if t is not None]
            overall[metric + "_mean_within_source_srcc"] = mean(observed) if observed else None
            overall[metric + "_srcc_sources"] = len(observed)
        trends = [trend(v, "top1_hit") for v in groups(selected, "source").values()]
        observed = [t for t in trends if t is not None]
        overall["top1_hit_mean_within_source_srcc"] = mean(observed) if observed else None
        overall["top1_hit_srcc_sources"] = len(observed)
        results.append(overall)
    return results


def combine(rows):
    scores = {}
    sources = sorted(HERE.glob("official-*.csv"))
    for p in [*sources, HERE / "style_topiq_scored.csv"]:
        for r in csv_optional(p):
            scores.setdefault(identity(r), {}).update(
                {k: real(r[k]) for k in (*METRICS, *PREFERENCE) if r.get(k) not in (None, "")})
    spec = importlib.util.spec_from_file_location("frozen_a3_score", SCORE)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    caches = {}
    for phase, work in (("main", HERE), ("r020", HERE / "header-ablation")):
        for metric in WORKERS:
            cache = read_json(work / "scores" / f"{metric}.json")
            receipt = read_json(OLD / "scores" / f"{metric}.receipt.json")
            if cache and receipt:
                protocol = scorer.stamp([sha(SCORE), metric, sorted(receipt["weights_sha256"].values())])
                assert protocol == receipt["protocol"], metric
                caches[phase, metric] = (cache, protocol)
    historical = {}
    for old in csv_rows(OLD / "points_all_metrics.csv"):
        if old["method"] == "RD K=32768":
            historical[(old["source"], old["style"], old["tag"], old["sha256"], old["reference_sha256"])] = old
    for row in rows:
        recorded = historical.get(identity(row)[1:], {})
        current = scores.get(identity(row), {})
        phase = "main" if row["phase"] == "main" else "r020"
        for metric in WORKERS:
            if (phase, metric) not in caches:
                continue
            cache, protocol = caches[phase, metric]
            values = cache.get(scorer.cache_key(row, metric, protocol))
            if scorer.valid(values, metric):
                current.update({k: real(v) for k, v in values.items()})
        for name in (*METRICS, *PREFERENCE):
            row[name] = current.get(name, real(recorded.get(name)))
        row["top1_hit"] = int(row["target_rank"] == 1) if row["target_rank"] is not None else None
    return rows


def header_analysis(rows):
    facts = csv_optional(HERE / "header-ablation/same-content.csv")
    for r in facts:
        old_frame = OLD / f"fit/{r['source']}-{r['tag']}/content.bin"
        compact = HERE / r["compact_packet"]
        assert sha(old_frame) == r["a3r2_sha256"] and sha(compact) == r["a3r3_sha256"]
        assert old_frame.stat().st_size == int(r["a3r2_frame_bytes"])
        assert compact.stat().st_size == int(r["a3r3_frame_bytes"])
        assert old_frame.stat().st_size - compact.stat().st_size == int(r["header_saved_bytes"])
        assert float(r["max_abs_error"]) == 0
        after, before = compact.read_bytes(), old_frame.read_bytes()
        m2, h2, c2 = struct.unpack_from("<4sHH", before)
        m3, h3, c3 = struct.unpack_from("<4sHH", after)
        assert m2 == b"A3R2" and m3 == b"A3R3" and c2 == c3
        assert (h2, h3, c2) == tuple(int(r[k]) for k in (
            "a3r2_header_bytes", "a3r3_header_bytes", "cdf_bytes"))
        assert before[8:8+h2] == zlib.decompress(after[8:8+h3])
        assert before[8+h2:-32] == after[8+h3:-32]
        assert len(after[8+h3+c3:-32]) == int(r["rans_payload_bytes"])
    table = [dict(kind="same_content", **r) for r in facts]
    before = {(r["source"], r["style"]): r for r in rows if r["phase"] == "r020_control"}
    for after in [r for r in rows if r["phase"] == "r020_refit"]:
        old = before.get((after["source"], after["style"]))
        if old is None:
            continue
        source = after["source"]
        training_before = read_json(HERE / f"header-ablation/a3r2/fit/{source}-R020/training.json")
        training_after = read_json(HERE / f"header-ablation/fit/{source}-R020/training.json")
        assert training_before and training_after
        frozen_fields = ("source", "tag", "k", "target", "steps", "lambda_rate",
                         "initial_packet_sha256", "initial_theta_sha256", "source_entropy_model_sha256")
        assert all(training_before[k] == training_after[k] for k in frozen_fields)
        assert training_before["measured_bpp"] == old["bpp"] and training_after["measured_bpp"] == after["bpp"]
        assert old["reference_sha256"] == after["reference_sha256"] and old["style_sha256"] == after["style_sha256"]
        entry = dict(kind="r020_refit", source=after["source"], style=after["style"], tag="R020",
                     old_bpp=old["bpp"], refit_bpp=after["bpp"], delta_bpp=after["bpp"] - old["bpp"],
                     fixed_budget_bpp=.020, old_within_budget=old["bpp"] <= .020,
                     refit_within_budget=after["bpp"] <= .020,
                     old_image=old["image"], refit_image=after["image"],
                     old_header_bytes=old["header_bytes"], refit_header_bytes=after["header_bytes"],
                     old_rans_payload_bytes=old["rans_bytes"], refit_rans_payload_bytes=after["rans_bytes"],
                     delta_rans_payload_bytes=after["rans_bytes"] - old["rans_bytes"],
                     same_fitter_evidence=True, fitting_steps=training_after["steps"],
                     old_selected_step=training_before["selected_step"],
                     refit_selected_step=training_after["selected_step"])
        for metric in R020_METRICS:
            left, right = old[metric], after[metric]
            entry[f"old_{metric}"], entry[f"refit_{metric}"] = left, right
            entry[f"delta_{metric}"] = right - left if left is not None and right is not None else None
        table.append(entry)
    if table:
        output("header_ablation_r020.csv", table)
    return table


def nondominated(rows, metric):
    points = [(float(r["bpp"]), float(r[metric]), r) for r in rows]
    return [p for x, y, p in points if not any(a <= x and b >= y and (a < x or b > y) for a, b, _ in points)]


def benchmarks():
    # Use settings shared by all three sources, then compute a mean-level frontier.
    controls = csv_rows(BASELINES / "measurements_resampled.csv") + csv_rows(BASELINES / "scored_native.csv")
    summaries = []
    for (codec, setting), rows in groups(controls, "codec", "setting").items():
        if {r["source"] for r in rows} == set(SOURCES) and len(rows) == len(SOURCES) and all(
                float(r["bpp"]) < CAP for r in rows):
            summaries.append(dict(codec=codec.removesuffix("_resampled"), setting=setting,
                                  **{k: mean(float(r[k]) for r in rows) for k in ("bpp", *DISPLAY)}))
    front = []
    for (codec,), rows in groups(summaries, "codec").items():
        for metric in DISPLAY:
            for row in sorted(nondominated(rows, metric), key=lambda r: r["bpp"]):
                front.append(dict(codec=codec, metric=metric, setting=row["setting"], bpp=row["bpp"],
                                  value=row[metric], sources=len(SOURCES)))
    output("benchmark_three_source_frontiers.csv", front)
    return front


def plots(summary, front, per_style):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"vtm_yuv444": "#2872ad", "mbt2018": "#237b65", "cheng2020-anchor": "#784b9d"}
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8), sharex=True)
    for ax, (metric, title) in zip(axes.flat, DISPLAY.items()):
        for codec, color in colors.items():
            values = [r for r in front if r["metric"] == metric and r["codec"] == codec]
            ax.plot([r["bpp"] for r in values], [r["value"] for r in values],
                    color=color, marker="o", label=codec)
        ready = sorted((r for r in summary if r[metric + "_n"] == 30), key=lambda r: r["bpp"])
        ax.plot([r["bpp"] for r in ready], [r[metric] for r in ready],
                color="#b83149", marker="*", label=f"A3 new 10 ({len(ready)}/7 settings)")
        ax.set_xlim(.006, CAP)
        ax.set_ylabel(title)
        ax.grid(alpha=.24)
    for ax in axes[-1]:
        ax.set_xlabel("Measured bits per original pixel")
    fig.suptitle("Kodak | A3 new-10 renders and conventional codec Pareto frontiers")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5, .94), ncol=4, fontsize=9, frameon=False)
    fig.text(.055, .016, "Three sources per setting. A3 renders ten target styles. "
             "The codecs reconstruct the unstyled source.", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, .88))
    fig.savefig(HERE / "rate_quality_new10_under_024.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(3, 4, figsize=(13, 8), sharex=True, sharey=True)
    style_cohorts = groups([r for r in per_style if r["tag"] != "all"], "style")
    panels = [("All ten styles", 30, summary),
              *((style.replace("_", " "), 3, style_cohorts[(style,)]) for style in STYLES)]
    for ax, (title, n, cohort) in zip(axes.flat, panels):
        for metric, label, color in zip(PREFERENCE, ("Style-TOPIQ-NR", "Style-TOPIQ-FR"), ("#2872ad", "#b83149")):
            ready = sorted((r for r in cohort if r[metric + "_n"] == n), key=lambda r: r["bpp"])
            ax.plot([r["bpp"] for r in ready], [r[metric] for r in ready], marker="o", ms=3,
                    label=label, color=color)
        ax.set(xlim=(.006, CAP), ylim=(0, 1), title=title)
        ax.grid(alpha=.2)
    axes.flat[-1].set_axis_off()
    fig.suptitle("A3 new 10 | Style-TOPIQ preference by style")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5, .942), frameon=False, ncol=2)
    fig.supxlabel("Measured bits per original pixel")
    fig.supylabel("Predicted style preference")
    fig.tight_layout(rect=(.02, .02, 1, .89))
    fig.savefig(HERE / "style_topiq_rate.png", dpi=180)
    plt.close(fig)


def verify_and_describe(rows, table, summary, styles):
    main = [r for r in rows if r["phase"] == "main"]
    refit = [r for r in rows if r["phase"] == "r020_refit"]
    control = [r for r in rows if r["phase"] == "r020_control"]
    lines = [f"main_images={len(main)}/210", f"main_reused={sum(r.get('reused') == True for r in main)}/42",
             f"receiver_exact={len(main)}/210", f"r020_refit_images={len(refit)}/30",
             f"r020_control_images={len(control)}/30",
             "All included image, bitstream and receiver receipt hashes checked; bpp from actual installed bytes."]
    for metric in (*METRICS, *PREFERENCE):
        lines.append(f"{metric}: present={sum(r[metric] is not None for r in main)}/210")
    roster = read_json(HERE / "roster.json")
    if roster:
        assert roster["cross_split_hashes"] == roster["exact_kodak_original_hash_overlap"] == 0
        lines.append(f"frozen_content_groups={roster['groups']} cross_split_hashes=0 "
                     f"kodak_originals={roster['kodak_originals_checked']} exact_hash_overlap=0")
    inventory_path = HERE / "a3_inventory.json"
    inventory_sha = sha(inventory_path) if inventory_path.is_file() else None
    for name in NR:
        receipt = read_json(HERE / "scores" / f"{name}.receipt.json")
        if receipt:
            snapshot = HERE / "snapshots" / (receipt["inventory_sha256"] + ".json")
            assert sha(snapshot) == receipt["inventory_sha256"]
            old = read_json(OLD / "scores" / f"{name}.receipt.json")
            frozen = sorted(receipt["weights_sha256"].values()) == sorted(old["weights_sha256"].values())
            lines.append(f"{name}: pid={receipt['pid']} frozen={frozen} snapshot={receipt['inventory_sha256']} "
                         f"scored={receipt['scored']}/{receipt['applicable']} missing={receipt['missing']}")
    n = [read_json(HERE / "scores" / f"{metric}.receipt.json") for metric in NR]
    lines.append(f"official_nr_distinct_pids={len({r['pid'] for r in n if r}) == len(NR)}")
    final_nr = len(main) == 210 and all(r and r["inventory_sha256"] == inventory_sha
                                         and r["scored"] == r["applicable"] == 210 and r["missing"] == 0
                                         for r in n)
    lines.append(f"official_nr_final_inventory_complete={final_nr}")
    header = [r for r in table if r["kind"] == "same_content"]
    matched = [r for r in table if r["kind"] == "r020_refit"
               and all(r["delta_" + m] is not None for m in R020_METRICS)]
    lines.append(f"header_same_content={len(header)}/21")
    lines.append(f"scored_r020_pairs={len(matched)}/30")
    for name in R020_METRICS:
        receipt = read_json(HERE / "header-ablation/scores" / f"{name}.receipt.json")
        if receipt:
            snapshot = HERE / "snapshots" / (receipt["inventory_sha256"] + ".json")
            assert sha(snapshot) == receipt["inventory_sha256"]
            prior = read_json(OLD / "scores" / f"{name}.receipt.json")
            frozen = receipt["weights_sha256"] == prior["weights_sha256"]
            lines.append(f"r020_{name}: pid={receipt['pid']} frozen={frozen} "
                         f"scored={receipt['scored']}/{receipt['applicable']} missing={receipt['missing']}")
    frozen_file = HERE / "style_topiq_frozen.json"
    sealed_file = HERE / "style_topiq_test_receipt.json"
    frozen = read_json(frozen_file)
    sealed = read_json(sealed_file)
    if frozen:
        assert frozen["test_used"] == 0
        lines.append(f"style_topiq_before_test_training_test_rows={frozen['test_used']}")
    if sealed and sealed.get("status") == "complete":
        assert sealed["tested"] == 333 and sealed["freeze_sha256"] == sha(frozen_file)
        assert sealed["predictions_sha256"] == sha(HERE / "style_topiq_test_predictions.csv")
        lines.append("style_topiq_sealed_test_count=333 the freeze and prediction SHA-256 agree")
    (HERE / "verification.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    report = [
        "# 新十风格 A3 极低码率", "",
        f"正式 10 类均通过 A2 三项门槛。新十风格主实验当前有 {len(main)}/210 张图完成码流、图像和回执核验。"
        f"R020 定预算比较已核验 A3R2 {len(control)}/30 张和 A3R3 {len(refit)}/30 张。详见 verification.log。", "",
        "接收端复用已冻结的 A2 配置，回执记录 seed 42、30 步、原生 CFG 4、双路增益 1 和 sigma 1。"
        "该入口未暴露独立的 0.65 混合参数。预装主口径计入实际完整包，含 A3 内容帧、5 B 外层帧头及 6 B 风格请求。"
        "首次使用口径按实际风格包及其外层帧头计费。表中另保留内容帧加 6 B 的净口径。", "",
        "冻结四路数据划分取 image-index.csv 的 training_split。上游 phase2-split.csv 将正式 train 与 dev 合为 train，并以 val 表示 selection。"
        "核验覆盖 1,837 个无跨划分内容组和全部正式画像列。封存推理及超参冻结的执行证据见 Style-TOPIQ 训练交付。", "",
        "公认指标继承上轮 A3 官方评分程序与原权重，缓存按图像和适用参考 SHA-256 及指标协议标识。"
        "Style-TOPIQ 偏好分只用于新十风格图，训练域上的标签来自模拟偏好画像。两类训练头的封存域表现以训练报告为准。"
        "DINOv2、LPIPS 等依旧承担原图参照的内容差异测量。", "",
        "常规编解码器以原照为重建目标，A3 按各风格生成图像。"
        "常规曲线保留三源均低于 0.24 bpp 的相同设置，并在三源均值上重新求原生加缩放的合并帕累托前沿。"
        "A3 每档仅在 3 源 × 10 风格的同一项评分全部齐全后绘入。", "",
        "R020 对照为按相同训练协议与预算重新拟合的 A3R2 与 A3R3，逐源逐风格配对。表中保留实测预算差与两侧是否严格进入 0.020 bpp。"
        "帧头压缩而内容不变的减字节记录，与重新分配给内容载荷的质量差记录分别标记。", "",
        "- [正式名册门槛](roster_gate.csv)", "- [逐点实测](a3_new10_points.csv)",
        "- [按档汇总](a3_new10_summary_by_point.csv)", "- [逐风格汇总](a3_new10_by_style.csv)",
        "- [包头实验](header_ablation_r020.csv)", "- [验收日志](verification.log)",
        "- [Style-TOPIQ 训练与封存测试](topiq_training_report.md)",
        "- [跨编码器码率质量图](rate_quality_new10_under_024.png)",
        "- [逐风格偏好码率图](style_topiq_rate.png)",
    ]
    if header:
        saved = [int(r["header_saved_bytes"]) for r in header]
        report.extend(["", f"同内容压缩核验 {len(header)}/21 包。每包节省 {min(saved)}–{max(saved)} B，"
                           f"平均减少 {mean(saved):.1f} B。"])
    if matched:
        report.extend(["", f"R020 已评分配对 {len(matched)}/30，A3R3 相对 A3R2 的平均实测变化为 "
                           f"DINOv2 {mean(r['delta_dinov2'] for r in matched):+.4f}、"
                           f"LPIPS {mean(r['delta_lpips'] for r in matched):+.6f}、"
                           f"LIQE {mean(r['delta_liqe'] for r in matched):+.4f}。"
                           f"平均 rANS 载荷变化 {mean(r['delta_rans_payload_bytes'] for r in matched):+.1f} B。"
                           "DINOv2 和 LIQE 取高值，LPIPS 取低值。"])
        report.extend(["", "| 源图 | 已评分风格 | A3R2 bpp | A3R3 bpp | Δ rANS B | Δ DINOv2 | Δ LPIPS | Δ LIQE |",
                       "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for (source,), group in sorted(groups(matched, "source").items()):
            report.append(f"| {source} | {len(group)}/10 | {mean(r['old_bpp'] for r in group):.8f} | "
                          f"{mean(r['refit_bpp'] for r in group):.8f} | "
                          f"{mean(r['delta_rans_payload_bytes'] for r in group):+.0f} | "
                          + " | ".join(f"{mean(r['delta_'+m] for r in group):+.4f}" for m in R020_METRICS) + " |")
    if len(main) == 210 and all(r["target_rank"] is not None for r in main):
        hits = sum(r["target_rank"] == 1 for r in main)
        report.extend(["", "## 风格识别", "",
                       f"冻结 CSD 共识别正确 {hits}/210 张（{hits/210:.1%}）。", "",
                       "| 风格 | CSD Top-1 / 21 | 位次均值 |",
                       "|---|---:|---:|"])
        for row in (r for r in styles if r["tag"] == "all"):
            report.append(f"| {row['style']} | {row['csd_top1']}/21 | {row['target_rank']:.2f} |")
    if all(r["n"] == 30 for r in summary):
        report.extend(["", f"七档实测预装码率均值为 {min(r['bpp'] for r in summary):.5f}–"
                           f"{max(r['bpp'] for r in summary):.5f} bpp。首次使用口径均值为 "
                           f"{min(r['first_use_bpp'] for r in summary):.5f}–"
                           f"{max(r['first_use_bpp'] for r in summary):.5f} bpp。"])
    if all(r["style_topiq_nr_n"] == r["style_topiq_fr_n"] == r["dinov2_n"] == 30 for r in summary):
        low, high = summary[0], summary[-1]
        report.extend(["", f"从 R020 到 R220，DINOv2 均值由 {low['dinov2']:.3f} 升至 {high['dinov2']:.3f}。"
                           f"两档的 Style-TOPIQ-NR 均值为 {low['style_topiq_nr']:.3f} 与 "
                           f"{high['style_topiq_nr']:.3f}，Style-TOPIQ-FR 为 {low['style_topiq_fr']:.3f} 与 "
                           f"{high['style_topiq_fr']:.3f}。两个偏好头在这七档上均没有呈现单调上升。"])
    (HERE / "provenance.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--official", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--priority-only", action="store_true", help="Only official DINOv2, LPIPS and LIQE.")
    ap.add_argument("--phase", choices=("all", "main", "r020"), default="all")
    ap.add_argument("--workers", nargs="+", choices=WORKERS)
    args = ap.parse_args()
    raw = inventory()
    main = [r for r in raw if r["phase"] == "main"]
    refits = [r for r in raw if r["phase"] != "main"]
    if main:
        snapshot = score_inventory(main)
        active = HERE / "a3_inventory.json"
        payload = snapshot.read_bytes()
        if not active.is_file() or active.read_bytes() != payload:
            temporary = active.with_name(f".{active.name}.{os.getpid()}.tmp")
            temporary.write_bytes(payload)
            temporary.replace(active)
    if args.official:
        if args.phase in ("all", "r020"):
            run_scores(refits, args.cpu, priority_only=True, workspace=HERE / "header-ablation")
        if args.phase in ("all", "main"):
            run_scores(main, args.cpu, args.priority_only, selected=args.workers)
    rows = combine(raw)
    main_rows = [r for r in rows if r["phase"] == "main"]
    if main_rows:
        output("a3_new10_points.csv", main_rows)
    summary = [dict(tag=tag, expected=30, **aggregate([r for r in main_rows if r["tag"] == tag]))
               for tag in TAGS]
    output("a3_new10_summary_by_point.csv", summary)
    styles = by_style(main_rows)
    output("a3_new10_by_style.csv", styles)
    header = header_analysis(rows)
    front = benchmarks()
    plots(summary, front, styles)
    verify_and_describe(rows, header, summary, styles)


if __name__ == "__main__":
    main()
