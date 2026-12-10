"""Render a concise Markdown summary from the confirmed, hash-bound panels."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/weekly-1210-fr/confirmation"
GUARDS = {
    "nr_r03_target_style_score": "目标 R03",
    "csd_top1": "CSD Top-1",
    "official_topiq_nr_cpu": "通用 TOPIQ-NR",
    "liqe_cpu": "LIQE",
}


def signed(value):
    return f"{value:+.4f}"


def article(folder, result):
    variant = [("S0", result["baseline"]), ("候选直出", result["candidate_only"]),
               ("R03 回退", result["receiver_fallback"])]
    text = [
        f"## {result['scheme']}",
        "",
        f"回退 {result['fallbacks']}/60 个场景。分源回退数为 " +
        "、".join(f"{src} {count}/20" for src, count in result["fallback_counts_by_source"].items()) + "。",
        "",
        "| 输出 | R220−R015 PSNR / dB | 相邻 PSNR 上升比例 | 相对 S0 的端点增益差 95% 区间 / dB | 原门槛 |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for name, stats in variant:
        gain = signed(stats["gains"]["R015"]["psnr_db"])
        win = stats["adjacent_psnr_win_fraction"]
        low, high = stats["paired_psnr_gain_ci95"]
        ci = "—" if name == "S0" else f"[{signed(low)}, {signed(high)}]"
        passed = "基线" if name == "S0" else ("通过" if stats["passed"] else "未通过")
        text.append(f"| {name} | {gain} | {win:.2%} | {ci} | {passed} |")
    text.extend(["", "| 输出 | R_text→R220 改善指标数 | R015→R220 改善指标数 | 未通过的门槛 |",
                 "| --- | ---: | ---: | --- |"])
    labels = dict(endpoints="两端点改善数", psnr="低码率 PSNR", high_rate="高码率 PSNR", **GUARDS)
    for name, stats in variant[1:]:
        bad = "、".join(labels[key] for key, passed in stats["checks"].items() if not passed) or "—"
        counts = stats["improved_metric_counts"]
        text.append(f"| {name} | {counts['R_text']}/4 | {counts['R015']}/4 | {bad} |")
    text.extend(["", "| 相对 S0 的均值差 | " + " | ".join(GUARDS.values()) + " |",
                 "| --- | ---: | ---: | ---: | ---: |"])
    for name, stats in variant[1:]:
        text.append("| " + name + " | " + " | ".join(signed(stats["guardrail_differences"][m]) for m in GUARDS) + " |")
    text.extend(["", f"[逐场景图像与指标]({folder}/paired_selection.csv) · "
                 f"[逐源指标与门槛]({folder}/results.json) · [冻结评分回执]({folder}/scores.receipt.json)", ""])
    return text


def main():
    results = sorted(OUT.glob("*/results.json"))
    if not results:
        raise SystemExit("Confirmation results have not arrived")
    text = ["# 三源独立确证结果", "",
            "独立重复单位为 kodim04、kodim09、kodim18 三个源图。"
            "每个源的四风格和五档码率均为同源配对重复。R03 是回退的输入，"
            "R03 门槛通过属于规则内约束。源级区间只基于本次三源。 [确证协议](protocol.md)", ""]
    for path in results:
        text.extend(article(path.parent.name, json.loads(path.read_bytes())))
    (OUT / "report.md").write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

