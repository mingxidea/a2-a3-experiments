"""Compare the 98- and 24-epoch schedules using seed-matched runs and identical source draws."""
import argparse
import json
from pathlib import Path

import numpy as np

from compare_runs import (HERE, LEGACY, METRICS, RATINGS_FILE, default_baselines, load_run,
                          metric_array, metric_deltas, metric_dict, read_labels, resample, summarize)


def read(path):
    return json.loads(path.read_bytes())


def evidence(root, run):
    trace = read(root / "dev_trace.json")
    selection = read(root / "dev_report.json")
    chosen = run.info["selected_epoch"]
    counts = [int(epoch["updates"]) for epoch in trace]
    if not counts or any(x != 47 for x in counts) or not 1 <= chosen <= len(trace):
        raise ValueError(f"Training trace incomplete at {root}")
    tiers = selection["dev_reference_tiers"]
    if selection["mode"] == "fr" and tiers.get("status") != "complete":
        raise ValueError(f"Pending archived three-tier evaluation at {root}")
    return dict(directory=root.name, weights=run.info["checkpoint_sha256"],
                predictions=run.info["predictions_sha256"], completed_epochs=len(trace),
                selected_epoch=chosen, selected_weights=run.info["selected_weights"],
                trained_updates=sum(counts), selected_updates=sum(counts[:chosen]),
                matched_gt_mismatched=(selection.get("ref_mismatch") or {}).get("matched_preference_win_rate"),
                matched_gt_degraded=tiers.get("matched_minus_degraded", {}).get("matched_preference_win_rate"))


def compare(mode, stage, decision, ranking, labels, samples):
    ids, groups, truth, manifest_sha = labels
    seeds, arms, details = [], {}, {}
    for item in decision["runs"]:
        long = stage / "budget-runs" / item["run"]
        seed = read(long / "protocol.json")["seed"]
        short = stage / "runs" / long.name.replace("-e98-s", "-s")
        middle = stage / "runs" / next(s for s in ranking["runs"] if s.endswith(f"-s{seed}"))
        p, q = [read(path / "protocol.json") for path in (short, long)]
        differing = {k for k in set(p) | set(q) if p.get(k) != q.get(k)}
        if differing != {"epochs"} or (p["epochs"], q["epochs"]) != (24, 98):
            raise ValueError(f"Unexpected protocol differences for {mode}/{seed}: {differing}")
        batches = [read(path / "gradient_smoke.json")["train_ids"] for path in (short, long)]
        if batches[0] != batches[1] or len(batches[0]) != 32:
            raise ValueError(f"First real minibatches differ for {mode}/{seed}")
        seeds.append(seed)
        for name, root in (("post24",short), ("post98",long), ("mid",middle)):
            run = load_run(root, mode, ids, truth, manifest_sha)
            arms[name, seed] = run
            details.setdefault(name, {})[seed] = evidence(root, run)
    if seeds != ([20261120,20261121,20261122] if decision["primary_pareto_improved"] else [20261120]):
        raise ValueError(f"Unexpected replication decision for {mode}: {seeds}")
    baselines = default_baselines(mode)
    for name, root in baselines:
        arms[name, None] = load_run(root, mode, ids, truth, manifest_sha)
    all_draws, count = resample(truth, truth, [r.predictions for r in arms.values()], groups,
                                samples=samples, seed=20261120)
    if count != 267:
        raise ValueError("Development source groups differ")
    draws = dict(zip(arms, all_draws, strict=True))
    contrasts = {}
    summary = {}
    for name in ["post98","post24","mid",*[k for k, _ in baselines]]:
        which = [(name,s) for s in seeds] if (name,seeds[0]) in arms else [(name,None)]
        points = np.stack([metric_array(arms[key].absolute) for key in which])
        summary[name] = dict(mean=metric_dict(points.mean(axis=0)), by_seed={
            str(k[1]) if k[1] is not None else "fixed": arms[k].absolute for k in which})
        if name != "post98":
            long_draw = np.stack([draws["post98", s] for s in seeds]).mean(axis=0)
            other_draw = np.stack([draws[k] for k in which]).mean(axis=0)
            delta = metric_deltas(summary["post98"]["mean"], summary[name]["mean"])
            contrasts[name] = summarize(long_draw - other_draw, delta, .95)
    return dict(seeds=seeds, selected_additional_seeds=decision["primary_pareto_improved"],
                metrics=summary, post98_minus=contrasts, traces=details)


def render(results, stage):
    lines = ["# 仅训练后段注意力，延长优化预算的对照", "",
             "两套配置从相同初始化重新训练。每次实际更新使用 32 张图，每轮 47 次。上限由 24 轮（1,128 次）改为 98 轮（4,606 次），接近历史 batch 8 的 4,608 次上限。暖启动和余弦学习率均按各自的上限重新计算。下表列出早停前实际更新次数和所选权重对应的更新次数。", "",
             "开发集共 429 张图、267 个来源组。先比较固定主种子 20261120，只有长预算同时提高 SRCC 且 RMSE 持平或降低时，才复核另外两个种子。三种子数据取各自指标的均值。", "",
             "| 分支 | 种子 | 训练轮数 | 实际更新 | 入选更新 | 风格 SRCC | PLCC | RMSE | 正确参考胜过错配 / 降质 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for mode, r in results.items():
        for seed, t in r["traces"]["post98"].items():
            m = r["metrics"]["post98"]["by_seed"][str(seed)]["macro"]
            ref = "—" if mode == "nr" else f'{t["matched_gt_mismatched"]:.2%} / {t["matched_gt_degraded"]:.2%}'
            lines.append(f'| {mode.upper()} | {seed} | {t["completed_epochs"]} | {t["trained_updates"]} | {t["selected_updates"]} | {m["srcc"]:.5f} | {m["plcc"]:.5f} | {m["rmse"]:.5f} | {ref} |')
    lines.extend(["", "同一批训练种子的绝对指标如下。FR 的跨源和降质均按每张图的十个画像分别判断是否严格胜出。", "",
                  "| 分支 | 配置 | 训练种子数 | SRCC | PLCC | RMSE | 正确参考胜过错配 | 正确参考胜过降质 |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for mode, r in results.items():
        for name, description in (("post24", "后段 24 轮上限"), ("post98", "后段 98 轮上限"), ("mid", "1.2 中段")):
            m = r["metrics"][name]["mean"]["macro"]
            traces = list(r["traces"][name].values())
            rates = ["—", "—"]
            if mode == "fr":
                rates = [f'{np.mean([t[k] for t in traces]):.2%}' for k in ("matched_gt_mismatched", "matched_gt_degraded")]
            lines.append(f'| {mode.upper()} | {description} | {len(traces)} | {m["srcc"]:.5f} | {m["plcc"]:.5f} | {m["rmse"]:.5f} | {rates[0]} | {rates[1]} |')
    for mode, r in results.items():
        m = r["metrics"]["post98"]["mean"]["macro"]
        gate = ((m["srcc"] > .8780 and m["rmse"] < .1100) if mode == "nr"
                else (m["srcc"] > .8731 and m["plcc"] > .8882 and m["rmse"] < .1103))
        status = "越过" if gate else "尚低于"
        lines.extend(["", f'{mode.upper()} 长预算的 {len(r["seeds"])} 个种子均值{status} 1.1 原定的数值门槛。'])
    lines.extend(["", "下表取长预算减去各对照配置。两侧共用 2,000 次来源组配对重采样。与中段和 24 轮配置比较时逐一种子配对。区间以本次训练种子为条件。", "",
                  "| 长预算分支 | 对照 | Δ SRCC [95% 区间] | Δ PLCC [95% 区间] | Δ RMSE [95% 区间] |",
                  "| --- | --- | --- | --- | --- |"])
    for mode, r in results.items():
        for name, diff in r["post98_minus"].items():
            values = []
            for metric in METRICS:
                m = diff["macro"][metric]
                lo, hi = m["interval"]
                values.append(f'{m["point_estimate"]:+.5f} [{lo:+.5f}, {hi:+.5f}]')
            lines.append(f'| {mode.upper()} | {name} | ' + " | ".join(values) + " |")
    lines.extend(["", "`post24` 为同设置、同种子的 24 轮后段模型。`mid` 为 1.2 的中段候选，FR 使用 0.05 参考排序项。`frozen-v1`、`R01-b4`、`R01-b8` 为同分支的历史固定权重。", "",
                  "[逐画像差值、种子和权重摘要](paired_step_budget.json) · [1.1–1.2 主实验](step1_2_report.md)"])
    receipt = stage / "real-smoke/phase13-real-384.json"
    if receipt.is_file():
        smoke = read(receipt)
        lines.extend(["", "## 384 像素与 22 画像头的真实首步验证", ""])
        for mode in ("nr","fr"):
            path = receipt.parent / smoke[mode]["output"] / "gradient_smoke.json"
            checks = read(path)
            updated = checks["output_row_gradient_backed_updates"]
            if not (checks["passed"] and checks["real_batch_size"] == 32 and checks["frozen_bn_modules"] == 53
                    and all(len(v) == 22 and all(v) for v in updated.values())):
                raise ValueError(f"Incomplete 384-pixel first step at {path}")
            head = "窄评分头的 22 行权重" if mode == "nr" else "22 个风格查询及 22 行读出权重"
            lines.extend([f'{mode.upper()} 从主种子的中段权重出发，使用 32 张真实训练图完成一次更新，输入尺寸为 384×384。{head}均获得梯度并实际变化。53 个 BatchNorm 层保持冻结。[首批记录]({path.relative_to(stage).as_posix()})', ""])
        lines.append("下一阶段的开发集比较将检验分辨率、辅助标签和评分头各自带来的收益。")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=HERE)
    args = parser.parse_args()
    stage = args.stage
    decisions = read(stage / "budget-runs/budget_decision.json")
    plan = read(stage / "runs/sweep.json")["bridge_confirmation"]
    if set(decisions) != {"fr", "nr"}:
        raise ValueError("Budget runs still in progress")
    labels = read_labels(stage / "train_dev.json", LEGACY / "data" / RATINGS_FILE)
    results = {m:compare(m, stage, decisions[m], plan[m], labels, 2000) for m in ("nr","fr")}
    payload = dict(split="dev", images=429, source_groups=267, bootstrap_samples=2000, bootstrap_seed=20261120,
                   confidence=.95, manifest_sha256=labels[-1], modes=results)
    (stage / "paired_step_budget.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    (stage / "step_budget_report.md").write_text(render(results, stage))
