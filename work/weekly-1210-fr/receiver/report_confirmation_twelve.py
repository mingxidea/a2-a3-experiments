"""Summarize the fully scored twelve-rate held-out confirmation."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/weekly-1210-fr/confirmation/twelve-rate"
METRICS = {"psnr_db": "PSNR", "ssim": "SSIM", "lpips_cpu": "LPIPS", "dino_mix": "DINO mix"}
ADJACENT = {**METRICS, "ms_ssim": "Y MS-SSIM", "dists": "DISTS", "ms_ssim_rgb": "RGB MS-SSIM"}
GUARDS = {"nr_r03_target_style_score": "目标 R03", "csd_top1": "CSD Top-1",
          "official_topiq_nr_cpu": "通用 TOPIQ-NR", "liqe_cpu": "LIQE"}
NAMES = {"S0": "S0", "Early": "Early 直出", "R03_fallback": "R03 回退"}


def main():
    evidence = json.loads((OUT / "results.json").read_bytes())
    outcomes = evidence["outcomes"]
    text = [
        "# 独立三源的十二档相邻码率检验",
        "",
        f"固定三源 × 四风格 × 十二档，共 {evidence['cells']} 个场景。每个方案有 12 条源图—风格轨迹，"
        f"每条 11 个实际 bpp 递增的相邻区间，共 {evidence['adjacent_pairs_per_route']} 次配对比较。"
        f"固定 R03 规则在 {evidence['fallback_count']}/{evidence['cells']} 个场景回退 S0。"
        "源级汇总按三个源等权，经验区间枚举三源的有放回采样。",
        "",
        "## 相邻严格改善与整条轨迹",
        "",
        "每格先给相邻严格改善数，再给十一段全部严格改善的轨迹数。LPIPS 和 DISTS 下降计为改善。Y/RGB MS-SSIM 和 DISTS 只用于补充检查。",
        "",
        "| 输出 | " + " | ".join(ADJACENT.values()) + " |",
        "| --- | " + " | ".join(["---:"] * len(ADJACENT)) + " |",
    ]
    for key, name in NAMES.items():
        result = outcomes[key]
        values = [f"{result['adjacent_wins'][m]}/132 · {result['all11_strict_trajectories'][m]}/12" for m in ADJACENT]
        text.append("| " + name + " | " + " | ".join(values) + " |")
    with (OUT / "strict_trajectories.csv").open(encoding="utf-8", newline="") as stream:
        trajectories = list(csv.DictReader(stream))
    for route in ("Early", "R03_fallback"):
        clips = [f"{r['source']} / {r['style']}" for r in trajectories
                 if r["route"] == route and r["psnr_db_all11_strict"] == "True"]
        low, high = outcomes[route]["paired_adjacent_win_difference_ci95"]
        text.extend(["", f"{NAMES[route]}的完整 PSNR 严格上升轨迹为{'、'.join(clips) or '零条'}。"
                     f"PSNR 相邻胜率相对 S0 的源级差值区间为 [{low:+.2%}, {high:+.2%}]。"])
    text.extend(["", "## 端点与绝对指标", "",
                 "| R015→R220 改善量 | PSNR / dB | SSIM | LPIPS 降幅 | DINO mix | Y MS-SSIM | DISTS 降幅 | RGB MS-SSIM |",
                 "| --- | " + " | ".join(["---:"] * len(ADJACENT)) + " |"])
    for key, name in NAMES.items():
        gain = outcomes[key]["endpoint_gains"]["R015"]
        text.append("| " + name + " | " + " | ".join(f"{gain[m]:+.4f}" for m in ADJACENT) + " |")
    columns = (*ADJACENT, *GUARDS)
    text.extend(["", "| 十二档绝对均值 | " + " | ".join([*ADJACENT.values(), *GUARDS.values()]) + " |",
                 "| --- | " + " | ".join(["---:"] * len(columns)) + " |"])
    for key, name in NAMES.items():
        means = outcomes[key]["absolute_means"]
        text.append("| " + name + " | " + " | ".join(f"{means[m]:.4f}" for m in columns) + " |")
    text.extend(["", "## 沿用先导的数值门槛", "",
                 "十二档结果是同一三源的码率网格扩展。下面用原规则检查包含更多档位后的指标，"
                 "其中相邻胜率和画质门槛基于十二档。R03 本身参与回退选择。",
                 "",
                 "| 输出 | 原数值门槛 | 未通过的检查 |",
                 "| --- | --- | --- |"])
    labels = dict(endpoints="端点指标改善数", psnr="低码率 PSNR", high_rate="高码率 PSNR", **GUARDS)
    for key in ("Early", "R03_fallback"):
        result = outcomes[key]
        status = "通过" if result["passed"] else "未通过"
        fails = "、".join(labels[k] for k, approved in result["checks"].items() if not approved) or "—"
        text.append(f"| {NAMES[key]} | {status} | {fails} |")
    errors = evidence["s0_rgb_replay"]["replayed_minus_archive"]
    text.extend(["", f"144 张 S0 复算与归档的 Y MS-SSIM 最大绝对差 {errors['ms_ssim']['max_abs']:.2g}，"
                 f"DISTS 复算减归档范围 [{errors['dists']['min']:+.2e}, {errors['dists']['max']:+.2e}]。",
                 "", "[逐区间](adjacent_intervals.csv) · [逐配对](adjacent_pairs.csv) · "
                 "[完整轨迹](strict_trajectories.csv) · [逐码率绝对均值](metrics_by_rate.csv) · "
                 "[图像哈希与回退标记](paired_selection.csv) · [完整统计与核验](results.json) · "
                 "[五档独立报告](../report.md)", ""])
    (OUT / "report.md").write_text("\n".join(text), encoding="utf-8")


if __name__ == "__main__":
    main()





