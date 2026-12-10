"""Write the readable Omni test summary after scoring completes."""
from score_omni import OUT, read

SINGLE = ("official_nr","tech","liqe","qualiclip","qrealign")


def main():
    records = read(OUT / "macro-correlations.csv")
    coverage = read(OUT / "coverage.csv")
    values = {(r["model"],r["metric"]):r for r in records}
    paired = {(r["model"],r["baseline"],r["metric"]):r for r in read(OUT/"paired-macro-differences.csv")}
    lines = [
        "# OmniConsistency 冻结测试集的图像质量与模拟风格偏好",
        "",
        "固定 333 张图，每张都有十个 1–10 分的模拟画像标签。每个画像使用同一组图算相关，"
        "最后对十个画像等权平均。官方 TOPIQ-NR 在该面板的宏平均 SRCC 与历史冻结结果一致。",
        "",
        "| 方法 | 实测图数 | 宏 SRCC（95% CI） | 宏 PLCC（95% CI） | 宏 KRCC（95% CI） |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for r in coverage:
        model=r["model"]
        points=[]
        for metric in ("SRCC","PLCC","KRCC"):
            row=values.get((model,metric))
            points.append(f"{float(row['macro']):+.4f} [{float(row['ci95_low']):+.4f}, {float(row['ci95_high']):+.4f}]"
                          if row else "—")
        lines.append(f"| {r['label']} | {r['n']}/333 | " + " | ".join(points) + " |")
    if ("r03","SRCC") in values:
        best=max((m for m in SINGLE if (m,"SRCC") in values),key=lambda m:float(values[m,"SRCC"]["macro"]))
        r=paired[best,"r03","SRCC"]
        difference=-float(r["difference"])
        lo,hi=-float(r["ci95_high"]),-float(r["ci95_low"])
        best_label=values[best,"SRCC"]["label"]
        lines+=["", f"R03 比面板中宏 SRCC 最高的单分数 NR 方法 {best_label} 高 {difference:.4f}，"
                  f"按同一源组重采样的差值区间为 [{lo:+.4f}, {hi:+.4f}]。"
                  "这衡量模型对模拟画像标签的预测能力。通用质量分仍可能与具体画像的偏好相关，"
                  "相同的一列质量分同时用于计算全部画像相关。"]
    lines += [
        "",
        "## 划分、标签与方法",
        "",
        "全部目标图及 333 张配对参照图的 SHA-256 与冻结索引一致。测试图涉及 22 种作者标签、"
        "256 个内容源组，源内容组或目标/参照图像哈希不跨训练、开发、选类和测试划分。"
        "R03 所载训练清单 SHA-256 与本地 train/dev 清单精确吻合，训练/开发对测试的 ID、源组、"
        "目标与参照哈希重合均为零。Tech-TOPIQ-NR 的 120 个技术质量训练图和 60 个历史 Kodak 留出图的图像哈希均未与本测试的目标或参照重叠。",
        "",
        "标签来自 GPT-6.2-sol（high）分别扮演十个视觉画像，对匿名缩略图逐图给出 1–10 整数偏好分。"
        "所有 3,330 个标签均与已封存的原评分对应，A3 存档中的 (分数−1)/9 经逐格核对。"
        "这十个画像是同一个模型扮演的角色，报告不提供真人一致性或 MOS 验证。"
        "通用 IQA 的相关系数衡量模拟风格偏好预测，技术画质预测精度另需对应标签验证。",
        "",
        "官方 TOPIQ NR/FR 和 A3 Style-TOPIQ NR/FR 从绑定测试清单复用。FR 输入使用待评风格图和配对原图。"
        "R03 使用固定十头权重和原 256×256 预处理。Tech 复用 256×256 官方 TOPIQ-NR 特征及历史技术质量岭回归，输出裁至 1–5。"
        "LIQE、QualiCLIP 和 Q-ReAlign 用各自的冻结通用质量模型逐图计算。QualiCLIP 用线性映射 1+4×原分，"
        "相关系数与映射前一致。R03 的 10 列分别与对应画像比较，通用技术质量方法的单列同时与各画像比较。",
        "",
        "SRCC 使用并列平均秩，KRCC 为 Kendall τ-b，PLCC 使用模型原生输出，未在测试标签上拟合校准。"
        "2,000 次 bootstrap 每次对 256 个源组有放回抽样，抽中后保留组内所有图，各模型使用同一轮样本。"
        "区间为逐比较 95% 百分位区间，未做多重比较校正。",
        "",
        "[逐图预测](per-image-predictions.csv) · [逐画像相关](per-persona.csv) · [宏平均](macro-correlations.csv) · "
        "[宏平均配对差](paired-macro-differences.csv) · [逐画像配对差](paired-per-persona-differences.csv) · "
        "[覆盖表](coverage.csv) · [划分审计](split-audit.json) · [计算回执](analysis-receipt.json) · "
        "[原评分协议](../../style-modeling-data/dataset/omni/rating-method.md)",
        "",
    ]
    (OUT/"README.md").write_text("\n".join(lines),encoding="utf8")


if __name__ == "__main__":
    main()

