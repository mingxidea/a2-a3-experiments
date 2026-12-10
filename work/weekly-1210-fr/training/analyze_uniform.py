"""Compare the registered Beta T2 arm with the uniform-t T2 follow-up."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path
from statistics import fmean
import sys

WORK = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(WORK / "upstream/evaluation"))
from pilot import FR, KEYS, LIMITS, RATES, SCHEMES, SOURCES, STYLES, compare, number, paired_ci, profile, read, sha
from stage2_gate import CAPS, check, measured_rates, rate_slopes, table

BETA = "T2_beta25_relaxed"
UNIFORM = "T2_uniform_relaxed"
METHODS = SCHEMES[:2]
RATE_FIELDS = ("installed_bpp", "first_use_bpp")
FIT_SHA = "e92da59a5f5e38419c8cdb66aea9610616f8444439bd8ceb788bc2c0c2c8276a"
WEIGHTS = {"R015": 1.0, "R055": 0.30, "R120": 0.044, "R220": 0.006}


def load(path):
    return json.loads(path.read_bytes())


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_archive(root):
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        check(sha(root / name) == digest, f"Archive hash mismatch: {name}")


def arm_evidence(root, arm):
    rows = load(root / "prepared.json")
    packets = {(row["source"], row["style"], row["tag"]): row for row in rows}
    check(len(rows) == len(packets) == 48 and set(packets) == {key for key in KEYS if key[2] != "R_text"},
          f"{arm}: packet inventory")
    diagnoses, physical_files, training_records = {}, 0, 0
    for source, tag in product(SOURCES, RATES[1:]):
        folder = root / "fit" / f"{source}-{tag}"
        record = load(folder / "verification.json")
        check((record["arm"], record["steps"], record["theta_lr"], record["source_fit_sha256"]) ==
              (arm, 120, .0025, FIT_SHA), f"{arm}: unexpected training configuration {source}-{tag}")
        check(0 < record["installed_bytes"] <= record["cap_bytes"] == CAPS[tag] and record["max_abs_error"] == 0,
              f"{arm}: cap/decode mismatch {source}-{tag}")
        diagnostic = record["onestep_z0_diagnostic"]
        check(diagnostic["noise_seed"] == 1073 and diagnostic["t"] == 1 and
              number(diagnostic, "mse") >= 0 and abs(number(diagnostic, "cosine_similarity")) <= 1.000001,
              f"{arm}: unexpected diagnostic {source}-{tag}")
        diagnoses[source, tag] = record
        history = folder / "training.json"
        if history.exists():
            detail = load(history)
            check(detail["steps"] == 120 and detail["lambda_rate"] == WEIGHTS[tag],
                  f"{arm}: training record mismatch {source}-{tag}")
            training_records += 1
        content = folder / "content.bin"
        if content.exists():
            check(sha(content) == record["content_sha256"], f"Unbound fitted content: {content}")
        for style in STYLES:
            row = packets[source, style, tag]
            check(row["installed_bytes"] == record["installed_bytes"] and
                  row["content_frame_sha256"] == record["content_sha256"], f"Unbound stream inventory: {row}")
            for kind, field, fingerprint in (("installed", "stream", "input_sha256"),
                                              ("first_use", "first_use_stream", "first_use_sha256")):
                check(row[f"{kind}_bytes"] * 8 / 393216 == number(row, f"{kind}_bpp"), f"Unexpected bpp: {row}")
                path = (root / row[field]).resolve()
                path.relative_to(root.resolve())
                if path.exists():
                    check(path.stat().st_size == row[f"{kind}_bytes"] and sha(path) == row[fingerprint],
                          f"Wire file mismatch: {path}")
                    physical_files += 1
    check(physical_files in (0, 96), f"{arm}: partial wire materialization")
    return packets, diagnoses, dict(physical_streams_rehashed=physical_files, training_logs_checked=training_records)


def score_path(root, download, arm, schedule):
    label = f"{arm}__{schedule}"
    internal = root / "render" / label / "scores.csv"
    return internal if internal.is_file() else download / label / "scores.csv"


def cadence(points, other):
    """Compute paired signed endpoint changes and source-cluster intervals."""
    arm, _ = profile(points)
    base, _ = profile(other)
    contrasts = {}
    for start in ("R_text", "R015", "R120"):
        contrasts[start] = {}
        for metric in FR:
            by_source = {source: arm[source][start][metric] - base[source][start][metric] for source in SOURCES}
            deltas = list(by_source.values())
            contrasts[start][metric] = dict(mean=fmean(deltas), ci95=paired_ci(deltas), by_source=by_source)
    return contrasts


def score_provenance(beta, uniform, path):
    if "official" in uniform:
        for field in ("evaluator_sha256", "versions", "clip_csd_weights"):
            check(beta[field] == uniform[field], f"Scoring provenance drift: {field}")
        check(beta["official"]["evalbundle"] == uniform["official"]["evalbundle"], "Frozen model drift")
        return {"protocol": "archived Linux"}

    repo = WORK.parents[1]
    left, right = beta["official"]["evalbundle"], uniform["evalbundle"]
    check(all(left[key] == right[key] for key in ("freeze_sha256", "nr_r03_sha256", "koniq_sha256")) and
          all(right["dino_sha256"][key] == value for key, value in left["dino_sha256"].items()),
          "Frozen A5 model drift")
    check(uniform["frozen"] and uniform["distinct_pids"] and uniform["rows"] == 60, "Invalid official receipt")
    for name, linux in beta["official"]["workers"].items():
        windows = uniform["workers"][name]
        check(linux["protocol"] == windows["protocol"] and
              set(linux["weights_sha256"].values()) == set(windows["weights_sha256"].values()),
              f"Official backend drift: {name}")
    lpips = uniform["components"]["lpips"]
    check(lpips["protocol"] == beta["lpips_worker"]["protocol"] and lpips["scored"] == 60 and
          set(lpips["weights_sha256"].values()) == set(beta["lpips_worker"]["weights_sha256"].values()),
          "LPIPS model/protocol drift")
    check(sha(path.with_suffix(".frozen.csv")) == uniform["points_sha256"] and
          sha(path.with_suffix(".inputs.csv")) == uniform["inputs_sha256"], "Unbound local frozen score files")
    driver = repo / "results/A7/ultralow-efficiency/score_local_backends.py"
    check(sha(driver) == uniform["driver_sha256"], "Local scoring driver SHA drift")
    for relative, expected in beta["clip_csd_weights"].items():
        check(sha(repo / relative) == expected, f"Local CLIP/CSD asset drift: {relative}")
    archived_scoring = load(WORK / "upstream/stage2/verification.json")["scoring"]["physical_weights_sha256"]
    for name, expected in uniform["stage0_weights"].items():
        check(any(relative.endswith("/" + name) and digest == expected for relative, digest in archived_scoring.items()),
              f"Stage 0 weight drift: {name}")
    check(len(uniform["stage0_weights"]) == 2 and
          uniform["stage0_worker_sha256"] == sha(WORK / "upstream/stage0/baseline.py"), "Stage 0 scorer drift")
    pids = [*uniform["pids"], lpips["pid"]]
    for worker in ("a5", "clip"):
        for execution in uniform["components"][worker]["executions"]:
            check(execution["attempts"][-1]["returncode"] == 0, f"Unsuccessful worker: {worker}")
            pids.append(execution["pid"])
    check(len(pids) == len(set(pids)) and len(pids) >= 5, "Overlapping scoring workers")
    metrics = (*FR, *LIMITS, "clip_i_cpu")
    smoke_root = WORK / "receiver/historical-smoke"
    smoke = read(smoke_root / "full.csv")
    smoke_receipt = load(smoke_root / "full.receipt.json")
    check(sha(smoke_root / "full.csv") == smoke_receipt["scores_sha256"] and
          smoke_receipt["driver_sha256"] == uniform["driver_sha256"], "Historical regression provenance")
    frozen = read(repo / "results/A7/metrics-and-complexity/kodak24_12rate_complete_all_metrics.csv")
    originals = {(row["source"], row["tag"], row["style"]): row for row in frozen}
    maxima = dict.fromkeys(metrics, 0.0)
    for row in smoke:
        match = originals[row["source"], row["tag"], row["style"]]
        check(all(row[field] == match[field] for field in ("image_sha256", "reference_sha256")), "Regression image drift")
        for metric in metrics:
            maxima[metric] = max(maxima[metric], abs(number(row, metric) - number(match, metric)))
    check(len(smoke) == 2 and all(gap < 1e-5 for gap in maxima.values()), "Frozen Windows regression drift")
    return {"protocol": "frozen Windows backend", "worker_pids": pids,
            "historical_regression_images": len(smoke), "historical_regression_max_abs_delta": maxima}


def render_report(report, out):
    lines = ["# Stage 2 均匀时间步与 Beta T2", "",
             "按同一接收调度比较两个 T2 臂。每个臂包含三源、四风格、五档。三个源各等权。"
             "两臂沿用 120 步和内容向量学习率 0.0025。端点区间来自三个源的精确聚类重采样。", "",
             "|调度|原门禁 Beta|原门禁 Uniform|R015→R220 PSNR 增益 Beta / Uniform (dB)|"
             "增益配对差 Uniform−Beta (dB)|R120→R220 PSNR 增益 Beta / Uniform (dB)|",
             "|---|---|---|---:|---:|---:|"]
    for schedule, values in report["schedules"].items():
        beta, uniform = values["beta_vs_original_s0"], values["uniform_vs_original_s0"]
        pair = values["uniform_minus_beta_endpoint_gain"]["R015"]["psnr_db"]
        lo, hi = pair["ci95"]
        lines.append(f"|{schedule}|{'通过' if beta['passed'] else '未通过'}|"
                     f"{'通过' if uniform['passed'] else '未通过'}|"
                     f"{beta['gains']['R015']['psnr_db']:+.3f} / {uniform['gains']['R015']['psnr_db']:+.3f}|"
                     f"{pair['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}]|"
                     f"{beta['gains']['R120']['psnr_db']:+.3f} / {uniform['gains']['R120']['psnr_db']:+.3f}|")
    for schedule, values in report["schedules"].items():
        uniform = values["uniform_vs_original_s0"]
        failed = ", ".join(name for name, passed in uniform["checks"].items() if not passed)
        counts = values["csd_hits"]
        lines.extend(["", f"- {schedule} 均匀臂失败项为 {failed or '无'}。"
                      f"CSD Top-1 命中（原 S0 / Beta / Uniform）为 "
                      f"{counts['original_s0']}/60、{counts['beta']}/60、{counts['uniform']}/60。"
                      f"R_text 锚点 PNG 有 {values['identical_text_anchor_images']}/12 对字节一致。"])
        if values["identical_text_anchor_images"] < 12:
            lines.append("  R_text 锚点出现跨运行差异，涉及 R_text 的对比同时含有渲染差异。")
    r = report["schedules"][METHODS[0]]["mean_bpp_difference_uniform_minus_beta"]
    lines.extend(["", "均匀臂减 Beta 臂的逐档平均实际码率差如下。", "",
                  "|档位|安装 bpp 差|首次使用 bpp 差|", "|---|---:|---:|"])
    for tag in RATES:
        lines.append(f"|{tag}|{r[tag]['installed_bpp']:+.8f}|{r[tag]['first_use_bpp']:+.8f}|")
    d = report["one_step_diagnostic_mean_difference_uniform_minus_beta"]
    runtime = report["training_runtime"]
    environments = {arm: sorted({(v["gpu"], v["torch"], v["cuda"]) for v in cells.values()})
                    for arm, cells in runtime.items()}
    lines += ["", f"固定 t=1、噪声种子 1073 的 12 点训练诊断中，均匀减 Beta 的平均 MSE 差为 "
              f"{d['mse']:+.5f}，余弦相似度差为 {d['cosine_similarity']:+.5f}。"
              "此诊断度量单次 latent 重建。最终图像保真和风格分数见评分表。", "",
              f"均匀臂重新核对了 {report['evidence']['uniform']['physical_streams_rehashed']} 个物理流文件。"
              "机器可读报告记录两臂运行环境、评分回执校验、原门禁、逐档码率和按实测 bpp 归一化斜率。"]
    if environments["beta"] != environments["uniform"]:
        lines += ["", f"训练环境存在差异。Beta 使用 {environments['beta']}，均匀臂使用 {environments['uniform']}。"]
    scoring = report["schedules"][METHODS[0]]["scoring_provenance"]
    if scoring["protocol"] == "frozen Windows backend":
        maxima = scoring["historical_regression_max_abs_delta"]
        lines += ["", "历史 Beta 使用 Linux 冻结评分，均匀臂使用 Windows 冻结评分。"
                  "已核对模型、协议、回执绑定的输入与评分文件，以及各成功后端的不同 PID。"
                  f"同一 Windows 后端复算 {scoring['historical_regression_images']} 个历史样本，"
                  f"九项复核指标的最大绝对差为 {max(maxima.values()):.3g}，CSD Top-1 命中一致。"]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(args):
    verify_archive(args.beta)
    history = load(args.beta / "stage2/stage2_gate_comparison.json")
    original_path = args.beta / "stage1_pilot/S0_baseline/scores.csv"
    check(sha(original_path) == history["input_sha256"][METHODS[0]], "Unexpected original S0 scores")
    original = table(original_path, METHODS[0])
    original_profile, _ = profile(original)
    beta_root = args.beta / "stage2" / BETA
    bp, bd, be = arm_evidence(beta_root, BETA)
    up, ud, ue = arm_evidence(args.uniform, UNIFORM)
    check(sha(beta_root / "prepared.json") == history["prepared_sha256"][BETA], "Unexpected Beta inventory")
    paired, diagnostic_rows, schedules = [], [], {}
    metric_fields = (*FR, *LIMITS, *RATE_FIELDS, "ms_ssim", "dists")
    for schedule in METHODS:
        path_b = score_path(beta_root, args.scores, BETA, schedule)
        path_u = score_path(args.uniform, args.scores, UNIFORM, schedule)
        check(sha(path_b) == history["input_sha256"][BETA + "__" + schedule], "Unexpected Beta scores")
        bt = table(path_b, BETA + "__" + schedule)
        ut = table(path_u, UNIFORM + "__" + schedule)
        receipt_b = load(path_b.with_suffix(".receipt.json"))
        receipt_u = load(path_u.with_suffix(".receipt.json"))
        scoring_evidence = score_provenance(receipt_b, receipt_u, path_u)
        identical_text_anchors = 0
        for key in KEYS:
            b, u = bt[key], ut[key]
            check(b["reference_sha256"] == u["reference_sha256"] == original[key]["reference_sha256"],
                  f"Reference drift: {key}")
            if key[2] == "R_text":
                check(all(b[field] == u[field] for field in RATE_FIELDS), f"Anchor rate drift: {key}")
                identical_text_anchors += b["image_sha256"] == u["image_sha256"]
            else:
                check(all(number(b, field) == number(bp[key], field) and number(u, field) == number(up[key], field)
                          for field in RATE_FIELDS) and bp[key]["style_sha256"] == up[key]["style_sha256"],
                      f"Score/packet mismatch: {key}")
            paired.append(dict(schedule=schedule, source=key[0], style=key[1], tag=key[2],
                               **{f"{field}_{arm}": number(row, field) for field in metric_fields
                                  for arm, row in (("beta", b), ("uniform", u))},
                               **{f"{field}_uniform_minus_beta": number(u, field) - number(b, field)
                                  for field in metric_fields}))
        bprofile, _ = profile(bt)
        uprofile, conflicts = profile(ut)
        beta_gate = compare(bprofile, original_profile)
        check(all(value == history["outcomes"][BETA + "__" + schedule][name]
                  for name, value in beta_gate.items()), f"Original gate failed to reproduce: {schedule}")
        rates = {tag: {field: fmean(number(ut[s, y, tag], field) - number(bt[s, y, tag], field)
                                  for s, y in product(SOURCES, STYLES)) for field in RATE_FIELDS} for tag in RATES}
        schedules[schedule] = dict(beta_vs_original_s0=beta_gate, uniform_vs_original_s0=compare(uprofile, original_profile),
                                   uniform_minus_beta_endpoint_gain=cadence(ut, bt), style_conflict_uniform=conflicts,
                                   identical_text_anchor_images=identical_text_anchors,
                                   beta_mean_installed_bpp=measured_rates(bt), uniform_mean_installed_bpp=measured_rates(ut),
                                   mean_bpp_difference_uniform_minus_beta=rates,
                                   normalized_slopes_per_0_01_installed_bpp=dict(beta=rate_slopes(bt), uniform=rate_slopes(ut)),
                                   csd_hits={name: sum(int(number(row, "csd_top1")) for row in values.values())
                                             for name, values in (("original_s0", original), ("beta", bt), ("uniform", ut))},
                                   scores_sha256=dict(beta=sha(path_b), uniform=sha(path_u)))
        schedules[schedule]["scoring_provenance"] = scoring_evidence
    for source, tag in product(SOURCES, RATES[1:]):
        left, right = bd[source, tag], ud[source, tag]
        check(left["runtime"]["shared_model"] == right["runtime"]["shared_model"] and
              left["runtime"]["module_sha256"] == right["runtime"]["module_sha256"], "Training model drift")
        b, u = left["onestep_z0_diagnostic"], right["onestep_z0_diagnostic"]
        diagnostic_rows.append(dict(source=source, tag=tag, installed_bytes_beta=left["installed_bytes"],
                                    installed_bytes_uniform=right["installed_bytes"],
                                    **{f"{key}_{arm}": number(row, key) for key in ("mse", "cosine_similarity")
                                       for arm, row in (("beta", b), ("uniform", u))},
                                    **{f"{key}_uniform_minus_beta": number(u, key) - number(b, key)
                                       for key in ("mse", "cosine_similarity")}))
    report = dict(schedules=schedules, evidence=dict(beta=be, uniform=ue),
                  original_s0_scores_sha256=sha(original_path),
                  training_runtime=dict(beta={f"{s}-{t}": row["runtime"] for (s, t), row in bd.items()},
                                        uniform={f"{s}-{t}": row["runtime"] for (s, t), row in ud.items()}),
                  one_step_diagnostic_mean_difference_uniform_minus_beta={
                      name: fmean(row[f"{name}_uniform_minus_beta"] for row in diagnostic_rows)
                      for name in ("mse", "cosine_similarity")})
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "paired_scores.csv", paired)
    write_csv(args.out / "first_step_diagnostics.csv", diagnostic_rows)
    (args.out / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
    render_report(report, args.out / "report.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--beta", type=Path, default=WORK / "beta")
    parser.add_argument("--uniform", type=Path, default=WORK / "download/T2_uniform_relaxed")
    parser.add_argument("--scores", type=Path, default=WORK / "download")
    parser.add_argument("--out", type=Path, default=Path("results/weekly-1210-fr/uniform"))
    main(parser.parse_args())
