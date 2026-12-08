# A5 · Kodak24 八档解耦评价与极低码率实码流对照

**VVC 和两个 CompressAI 基线均已补齐 0.015 与 0.020 bpp 的 24/24 源覆盖。** A5 的冻结 DINO 空间分在 1,920 次错配中全部选对原照，但轻度和重度裁切两项均低于预设门槛。A5 可以报告语义匹配与风格偏好两个读数；单靠当前内容分不足以验收几何保真。

## 我们的 A3 极低码率图像

Kodak01 的 0.015 和 0.020 bpp 两档各有十种目标风格。R015 全量 240 个已预装风格包实测均严格低于 0.015 bpp，范围为 0.01495361–0.01499430。下图展示其中两种 A3 风格和同源常规重建。[十风格双档图册与原尺寸 PNG](a3-lowrate-images/README.md) · [240 个 R015 逐包实测](a3-lowrate-images/r015_actual_streams.csv)

![原照、A3 风格化结果和常规重建](kodak24-pareto-8rate/kodim01_at_0015.png)

## VVC 和 CompressAI

历史 809 点含 209 个原生点和 600 个重采样点。沿用冻结编码器补充 264 个重采样点，包括 VTM 1/4 线性尺度 × 5 个 QP × 24 源，以及 MBT2018、Cheng2020 Anchor × 3 个尺度 × 24 源。完整实码流总计 1,073 个。每个新增点均先缩小、实编实解，最后升采样至原图尺寸。码率按完整文件字节数乘 8，除以原图的 393,216 像素。

| ≤0.015 bpp，同一设置须覆盖 24 源 | 历史覆盖 | 当前覆盖 | 最高内容分设置 | 平均 / 最高实际 bpp | DINO 空间分 ↑ | LPIPS ↓ |
|---|---:|---:|---|---:|---:|---:|
| VVC / VTM 4:4:4 | 21/24 | 24/24 | 1/4，QP46 | 0.0068 / 0.0132 | 0.2646 | 0.7419 |
| CompressAI MBT2018 | 22/24 | 24/24 | 1/6，q1 | 0.0066 / 0.0126 | 0.3256 | 0.7674 |
| CompressAI Cheng2020 Anchor | 21/24 | 24/24 | 1/6，q1 | 0.0069 / 0.0144 | 0.3643 | 0.7417 |
| A3R3 New10，十种风格等权 | 24/24 | 24/24 | R015 | 0.0150 / 0.0150 | 0.4199 | 0.7886 |

这个比较约束每张图的最高码率，入选设置的平均用量不同。A3 的 R015 采用预装风格，首次使用平均为 0.1056 bpp。常规编码器重建原照，A3 根据原照生成目标风格。LPIPS 在这组设置下均偏向常规重建。0.020 bpp 上限下，Cheng 的平均 DINO 空间分为 0.4318，A3 为 0.4215。A3 减 Cheng 的 24 源配对 95% 区间在两个预算都跨零，分别为 [−0.0092, +0.1205] 和 [−0.0709, +0.0493]。这些区间描述已选定的设置。

[实码流、评价后端与预算报告](kodak24-pareto-8rate/report.md) · [八档主表](kodak24-pareto-8rate/table1_kodak24_8rate_main.csv) · [八档预算与覆盖](kodak24-pareto-8rate/table2_budget_slices_8rate.csv) · [最低两档配对差](kodak24-pareto-8rate/paired_lowrate_content.csv) · [四联图 PDF](kodak24-pareto-8rate/fig1_dual_axis_pareto_8rate.pdf) · [Kodak01 实际解码图](kodak24-pareto-8rate/kodim01_at_0015.png)

## 风格偏好评分与内容保真

| Kodak24 完整图严格胜率 | R03 内容头 | A5 DINO 空间混合分 | A5 门槛 |
|---|---:|---:|---:|
| 对正确原照胜过错配原照 | 93.28% | 100.00%（1,920/1,920） | 99%，通过 |
| 胜过中心裁切至 80% 宽高的输出 | 63.44% | 52.86%（1,015/1,920） | 80%，未达 |
| 胜过中心裁切至 50% 宽高的输出 | 81.61% | 75.31%（1,446/1,920） | 90%，未达 |

按 24 个源图配对重采样 10,000 次，A5 两档裁切胜率的 95% 区间分别为 [43.65%, 61.93%] 和 [66.87%, 82.86%]，两个区间的上界均低于各自门槛。在同一批 1,920 图上重放的 R02 内容头，crop80 和 crop50 胜率为 67.97% 和 83.85%。R02 的完整图两列与八档归档逐值一致，与更早期四档独立扰动文件交叉核对时最大单分差为 0.00225。相同 DINO 模型在 Omni 开发集的 crop80 上为 406/429（94.64%）。Kodak24 上八个码率的 crop80 胜率仅 48.75%–57.50%，逐风格从 LEGO 的 21.35% 到 3D Chibi 的 73.44%。固定空间分对错配和裁切的敏感度不同，现有对照还不能把差异单独归因于某一项预处理或图像特性。

风格轴冻结种子 20261120 的 Omni 开发集宏平均 SRCC 为 0.88770，同一配置的三个种子均值为 0.88854。部署模型在 Kodak24 八档 17,280 对跨风格比较中的胜率为 95.16%。在 6,720 个同源同风格跨码率配对中，有 5,017 对随码率增加而提高了 DINO 空间分，其中 2,779 对的风格偏好分下降，占 55.39%。

[四条件及各代内容头对照](decoupled-eval/decoupled_eval_report.md) · [逐源、逐风格、逐档裁切结果](decoupled-eval/crop_sensitivity_by_group.csv) · [Omni 开发集分位数与胜率](decoupled-eval/omni_dev_content_axis.csv) · [各代模型与冲突分析](fr-tradeoff-analysis/fr_tradeoff_report.md)

## 使用与验证

- [独立双轴预测入口](decoupled-eval/predict_decoupled_a5.py) 接受 image、reference、style 及可选 id，导出十维风格分、目标风格分及四个 DINO 读数。[八图冒烟回执](decoupled-eval/smoke_receipt.json) · [可选官方画质开关回执](decoupled-eval/quality-smoke/smoke_scores.receipt.json) · [复跑命令与依赖版本](decoupled-eval/REPRODUCE.md)
- [离线真人盲评单文件](human-rate-audit/human_rate_audit_app.html) 可直接打开，内嵌全部图片。60 对题目覆盖十种风格和三种码率跃迁，含 38 个冲突对。只将这个 HTML 给评审者，独立钥匙保存在分析端。程序已用临时测试答卷验证翻页、刷新恢复和导出；目前有 0 份真实答卷。[浏览器核验](human-rate-audit/browser_smoke_receipt.json) · [真人答卷分析器](human-rate-audit/analyze_human_rate_audit.py)
- 历史代码和指标来自冻结提交 `2e274bf661ec9f995ee91f873314a71d73f3dbca`。新机器的默认处理器版本在完整图复现测试中超差，正式 Kodak 扰动推理使用 A4 的 transformers 4.37.2。1,920 张完整图 DINO 混合分最大绝对误差为 3.25×10⁻⁶，809 个常规基线的 CLS 最大误差为 1.13×10⁻⁶。
- 新增常规重建的 LPIPS、官方 TOPIQ-NR 和 LIQE 使用冻结 CUDA FP32。LPIPS 与 TOPIQ-NR 已有 CPU 重叠复核，LIQE 本轮未做 CPU/GPU 数值交叉复核。A3 主表沿用归档 CPU 指标。[独立 PID 和评分后端回执](kodak24-pareto-8rate/codec_quality_validation.json)
- [总验收及文件 SHA-256](verification.log) · [核验脚本](verify_a5.py) · [码流字节与哈希审计](kodak24-pareto-8rate/codec_stream_audit.json)

本次 GitHub 同步来自 M 盘的完整归档，验收记录保留两项裁切未达标结果。




