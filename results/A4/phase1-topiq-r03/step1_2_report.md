# Style-TOPIQ 开发集实验 · 阶段 1.1–1.2

已汇入 26 次正式训练，覆盖 16 组配置。完成规定三个种子的配置有 5 组。本地已核对 26 份最佳权重和 26 份逐图预测的 SHA-256。开发集为 429 张、267 个来源组，评测目标是经校准的十个画像偏好分。同源、同目标风格的独立真人多候选盲选仍待验证。

FR 解冻中段，并给跨源参考排序项 0.05 权重后，三种子纯风格宏 SRCC 为 0.878067，达到 0.878 门槛。正确参考胜过跨源错配的比例为 69.46%，胜过同源降质的比例为 66.21%。

NR 解冻中段后，三种子均值为 SRCC 0.888375、PLCC 0.902034、RMSE 0.099345。相对历史 b8，SRCC 提高 0.010331 [0.005718, 0.015495]。

## 历史开发集参照

| 模型 | 宏 SRCC | 宏 PLCC | 宏 RMSE | Ghibli SRCC | Origami SRCC | 3D_Chibi SRCC | 正确参考胜率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [NR R01-b4](<../../../results-r01/nr-post-attention/dev_report.json>) | 0.8662 | 0.8750 | 0.1254 | 0.7432 | 0.7787 | 0.8293 | — |
| [NR R01-b8](<../../../results-r01/nr-post-attention-b8-e24/dev_report.json>) | 0.8780 | 0.8894 | 0.1100 | 0.7699 | 0.7954 | 0.8517 | — |
| [NR frozen-v1](<../../../results-r01/nr-v1/dev_report.json>) | 0.7840 | 0.7931 | 0.1562 | 0.6058 | 0.7112 | 0.7232 | — |
| [FR R01-b4](<../../../results-r01/fr-transfer-nr-post-attention/dev_report.json>) | 0.8731 | 0.8797 | 0.1219 | 0.7594 | 0.7843 | 0.8387 | 49.58% |
| [FR R01-b8](<../../../results-r01/fr-transfer-nr-post-attention-b8-e24/dev_report.json>) | 0.8717 | 0.8882 | 0.1103 | 0.7547 | 0.7688 | 0.8287 | 51.07% |
| [FR frozen-v1](<../../../results-r01/fr-v1/dev_report.json>) | 0.7225 | 0.7379 | 0.1766 | 0.5023 | 0.5807 | 0.6665 | 47.55% |

旧 NR 与 FR 的 b4 训练预算为 12 轮，b8 为 24 轮。FR b4 是 R02 的纯风格基座。FR 1.1 门槛分别取自两个 FR 对照的优势项。

本表的 1.1 使用 batch 32，24 轮至多 1,128 次参数更新。历史 batch 8 的 24 轮为 4,608 次更新。等优化步数的对照预设上限为 batch 32 的 98 轮、4,606 次更新，实际步数受早停影响。该实验单独汇报。[步数对照协议](<protocol.md>) · `step_budget_report.md` · `paired_step_budget.json`

## 候选与重复训练

多种子行给出种子均值及样本标准差。单种子为初筛值。每个种子的完整指标和校验状态见[候选 CSV](<phase1_1_2_candidates.csv>)。

| 配置 | 种子数 | 宏 SRCC | 宏 PLCC | 宏 RMSE | Ghibli | Origami | 3D_Chibi | 正确胜错配 | 正确胜归档降质 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FR mid-bridge λ0.15 plcc Q0 裁切 | 3 | 0.8783 ± 0.0032 | 0.8953 ± 0.0022 | 0.1025 ± 0.0012 | 0.7637 ± 0.0070 | 0.7890 ± 0.0085 | 0.8308 ± 0.0107 | 50.08% | 48.97% |
| FR mid-bridge λ0.15 plcc Q0 裁切 参考项0.05 | 3 | 0.8781 ± 0.0032 | 0.8949 ± 0.0022 | 0.1033 ± 0.0014 | 0.7658 ± 0.0064 | 0.7892 ± 0.0075 | 0.8317 ± 0.0110 | 69.46% | 66.21% |
| FR post-attention λ0.15 pairwise Q0 | 1 | 0.8666 | 0.8840 | 0.1035 | 0.7291 | 0.7677 | 0.8180 | 51.63% | 50.98% |
| FR post-attention λ0.15 plcc Q0 | 1 | 0.8674 | 0.8852 | 0.1039 | 0.7445 | 0.7741 | 0.8142 | 50.61% | 49.60% |
| FR post-attention λ0.15 plcc Q0 裁切 | 3 | 0.8689 ± 0.0032 | 0.8874 ± 0.0020 | 0.1036 ± 0.0006 | 0.7441 ± 0.0094 | 0.7821 ± 0.0094 | 0.8178 ± 0.0253 | 51.09% | 50.05% |
| FR post-attention λ0.15 plcc Q64 | 1 | 0.8663 | 0.8846 | 0.1038 | 0.7369 | 0.7688 | 0.8136 | 50.93% | 50.21% |
| FR post-attention λ0.25 plcc Q0 | 1 | 0.8668 | 0.8850 | 0.1042 | 0.7440 | 0.7746 | 0.8125 | 50.89% | 48.93% |
| FR post-attention λ0.5 plcc Q0 | 1 | 0.8656 | 0.8836 | 0.1056 | 0.7460 | 0.7747 | 0.8108 | 50.23% | 48.76% |
| NR mid-bridge λ0.5 plcc Q0 | 3 | 0.8884 ± 0.0007 | 0.9020 ± 0.0008 | 0.0993 ± 0.0003 | 0.7854 ± 0.0045 | 0.8115 ± 0.0076 | 0.8562 ± 0.0034 | — | — |
| NR mid-bridge-layer4 λ0.5 plcc Q0 | 1 | 0.8877 | 0.9011 | 0.0997 | 0.7811 | 0.8077 | 0.8557 | — | — |
| NR post-attention λ0.15 plcc Q0 | 1 | 0.8687 | 0.8861 | 0.1034 | 0.7406 | 0.7905 | 0.8239 | — | — |
| NR post-attention λ0.25 plcc Q0 | 1 | 0.8690 | 0.8860 | 0.1036 | 0.7439 | 0.7931 | 0.8189 | — | — |
| NR post-attention λ0.5 pairwise Q0 | 1 | 0.8676 | 0.8838 | 0.1046 | 0.7318 | 0.7916 | 0.8291 | — | — |
| NR post-attention λ0.5 plcc Q0 | 3 | 0.8718 ± 0.0004 | 0.8877 ± 0.0002 | 0.1041 ± 0.0004 | 0.7538 ± 0.0028 | 0.7921 ± 0.0097 | 0.8364 ± 0.0127 | — | — |
| NR post-attention λ0.5 plcc Q0 裁切 | 1 | 0.8588 | 0.8775 | 0.1085 | 0.7331 | 0.7704 | 0.7918 | — | — |
| NR post-attention λ0.5 plcc Q64 | 1 | 0.8680 | 0.8857 | 0.1035 | 0.7351 | 0.7914 | 0.8212 | — | — |

1.1 已完成 16 次后段训练。1.2 已完成 9 次中段训练、1 次继续解冻 layer4 的训练。

共 14/14 个 FR 运行已逐图核对三档预测。每个运行含 429 张目标图，每张的匹配、跨源错配和同源降质参考均按归档 SHA-256 核对。胜率为同一目标、同一画像头的严格胜出比例，平分计入分母。

## 阶段门槛

1.1 使用 256×256 后段注意力结构。规定种子为 20261120、20261121、20261122。NR 同时要求三种子均值 SRCC > 0.8780、RMSE < 0.1100。FR 同时要求 SRCC > 0.8731、PLCC > 0.8882、RMSE < 0.1103，并检查第 16–24 轮过拟合。每次训练用 0.5 ×（宏 SRCC + 宏 PLCC − 宏 RMSE）选择轮次和 raw/EMA 权重。

1.2 的 NR 需在宏 SRCC、RMSE 两项优于同种子 1.1 基座。FR 需达到纯风格宏 SRCC ≥ 0.878，另检验正确参考胜率相对旧 FR b4 的增幅。解冻分支还须通过真实首步核验。CSV 记录每次训练第 16–24 轮实际覆盖与入选权重序列从区间峰值到末轮的 SRCC 落差。现有协议未预设严重掉点的数值界限。

| 配置 | 阶段判定 | FR 正确参考胜率相对旧 b4，百分点（95% 区间） |
| --- | --- | ---: |
| FR mid-bridge λ0.15 plcc Q0 裁切 | 1.2 风格达标，参考提升待区间支持 | +0.50 [-1.40, +2.53] |
| FR mid-bridge λ0.15 plcc Q0 裁切 参考项0.05 | 1.2 风格达标，参考提升区间高于零 | +19.88 [+17.86, +22.14] |
| FR post-attention λ0.15 pairwise Q0 | 待规定三种子复核 | +2.05 [+0.33, +3.96] |
| FR post-attention λ0.15 plcc Q0 | 待规定三种子复核 | +1.03 [-0.62, +2.80] |
| FR post-attention λ0.15 plcc Q0 裁切 | 1.1 三种子未达标 | +1.51 [+0.07, +3.01] |
| FR post-attention λ0.15 plcc Q64 | 待规定三种子复核 | +1.35 [-0.35, +3.21] |
| FR post-attention λ0.25 plcc Q0 | 待规定三种子复核 | +1.31 [-0.21, +3.00] |
| FR post-attention λ0.5 plcc Q0 | 待规定三种子复核 | +0.65 [-0.92, +2.34] |
| NR mid-bridge λ0.5 plcc Q0 | 1.2 三种子数值达标 | — |
| NR mid-bridge-layer4 λ0.5 plcc Q0 | 待规定三种子复核 | — |
| NR post-attention λ0.15 plcc Q0 | 待规定三种子复核 | — |
| NR post-attention λ0.25 plcc Q0 | 待规定三种子复核 | — |
| NR post-attention λ0.5 pairwise Q0 | 待规定三种子复核 | — |
| NR post-attention λ0.5 plcc Q0 | 1.1 三种子未达标 | — |
| NR post-attention λ0.5 plcc Q0 裁切 | 待规定三种子复核 | — |
| NR post-attention λ0.5 plcc Q64 | 待规定三种子复核 | — |

NR 中段与其各自种子的 1.1 基座在同一批源图上配对，父权重以各运行记录的 SHA-256 核对。以下为三个种子的平均差及 95% 来源组区间。

| NR 配置 | Δ 宏 SRCC | Δ 宏 PLCC | Δ 宏 RMSE |
| --- | ---: | ---: | ---: |
| NR mid-bridge λ0.5 plcc Q0 | +0.0166 [+0.0126, +0.0210] | +0.0144 [+0.0106, +0.0183] | -0.0048 [-0.0067, -0.0029] |

## FR 参考排序项的受控比较

两臂按训练种子、相同父权重、训练预算和参考映射配对。表中差值为权重 0.05 减去只用匹配参考训练的结果。主种子用于发现这组差异，另两个种子的单独复核见[参考排序项配对结果](<paired_ref_penalty.json>)。

| 指标 | 只用匹配参考 | 参考排序权重 0.05 | 三种子平均差 [95% 来源组区间] |
| --- | ---: | ---: | ---: |
| 纯风格宏 SRCC | 0.8783 | 0.8781 | -0.0002 [-0.0015, +0.0009] |
| 纯风格宏 PLCC | 0.8953 | 0.8949 | -0.0004 [-0.0014, +0.0005] |
| 纯风格宏 RMSE | 0.1025 | 0.1033 | +0.0008 [+0.0003, +0.0013] |
| 正确胜跨源错配，百分点 | 50.08 | 69.46 | +19.39 [+17.90, +20.90] |
| 正确胜同源降质，百分点 | 48.97 | 66.21 | +17.24 [+15.48, +18.98] |

正确胜错配在 10/10 个画像上提高，范围从 Oil_Painting 的 +7.54 到 3D_Chibi 的 +24.40 个百分点。正确胜降质在 10/10 个画像上提高，范围从 Oil_Painting 的 +1.94 到 Vector 的 +24.09 个百分点。逐画像区间按单个画像计算，未作多重比较校正。[逐画像配对结果](<fr_reference_by_style.csv>)

## 267 来源组配对比较

候选减历史基线。表内为宏 SRCC 差值及 95% 百分位区间。CSV 收录宏 PLCC、RMSE，配对记录含全部十个画像。按来源组计算的区间反映开发样本抽样波动，三种子间波动在上表单列。

| 配置 | 种子数 | 基线 | Δ 宏 SRCC [95% 区间] | 逐项记录 |
| --- | ---: | --- | ---: | --- |
| FR mid-bridge λ0.15 plcc Q0 裁切 | 3 | R01-b4 | +0.0051 [-0.0010, +0.0107] | [配对记录](<paired_phase12_fr.json>) |
| FR mid-bridge λ0.15 plcc Q0 裁切 | 3 | R01-b8 | +0.0066 [+0.0014, +0.0120] | [配对记录](<paired_phase12_fr.json>) |
| FR mid-bridge λ0.15 plcc Q0 裁切 | 3 | frozen-v1 | +0.1558 [+0.1417, +0.1716] | [配对记录](<paired_phase12_fr.json>) |
| FR mid-bridge λ0.15 plcc Q0 裁切 参考项0.05 | 3 | R01-b4 | +0.0049 [-0.0008, +0.0104] | [配对记录](<paired_phase12_fr.json>) |
| FR mid-bridge λ0.15 plcc Q0 裁切 参考项0.05 | 3 | R01-b8 | +0.0064 [+0.0013, +0.0117] | [配对记录](<paired_phase12_fr.json>) |
| FR mid-bridge λ0.15 plcc Q0 裁切 参考项0.05 | 3 | frozen-v1 | +0.1556 [+0.1415, +0.1713] | [配对记录](<paired_phase12_fr.json>) |
| FR post-attention λ0.15 pairwise Q0 | 1 | R01-b4 | -0.0065 [-0.0122, -0.0014] | [配对记录](<verification.log>) |
| FR post-attention λ0.15 pairwise Q0 | 1 | R01-b8 | -0.0051 [-0.0105, +0.0000] | [配对记录](<verification.log>) |
| FR post-attention λ0.15 pairwise Q0 | 1 | frozen-v1 | +0.1442 [+0.1303, +0.1598] | [配对记录](<verification.log>) |
| FR post-attention λ0.15 plcc Q0 | 1 | R01-b4 | -0.0058 [-0.0116, -0.0006] | [配对记录](<verification.log>) |
| FR post-attention λ0.15 plcc Q0 | 1 | R01-b8 | -0.0043 [-0.0097, +0.0009] | [配对记录](<verification.log>) |
| FR post-attention λ0.15 plcc Q0 | 1 | frozen-v1 | +0.1449 [+0.1313, +0.1605] | [配对记录](<verification.log>) |
| FR post-attention λ0.15 plcc Q0 裁切 | 3 | R01-b4 | -0.0042 [-0.0095, +0.0008] | [配对记录](<paired_phase11_fr.json>) |
| FR post-attention λ0.15 plcc Q0 裁切 | 3 | R01-b8 | -0.0028 [-0.0083, +0.0026] | [配对记录](<paired_phase11_fr.json>) |
| FR post-attention λ0.15 plcc Q0 裁切 | 3 | frozen-v1 | +0.1464 [+0.1326, +0.1614] | [配对记录](<paired_phase11_fr.json>) |
| FR post-attention λ0.15 plcc Q64 | 1 | R01-b4 | -0.0068 [-0.0128, -0.0014] | [配对记录](<verification.log>) |
| FR post-attention λ0.15 plcc Q64 | 1 | R01-b8 | -0.0054 [-0.0108, -0.0002] | [配对记录](<verification.log>) |
| FR post-attention λ0.15 plcc Q64 | 1 | frozen-v1 | +0.1439 [+0.1302, +0.1597] | [配对记录](<verification.log>) |
| FR post-attention λ0.25 plcc Q0 | 1 | R01-b4 | -0.0064 [-0.0119, -0.0012] | [配对记录](<verification.log>) |
| FR post-attention λ0.25 plcc Q0 | 1 | R01-b8 | -0.0049 [-0.0101, -0.0002] | [配对记录](<verification.log>) |
| FR post-attention λ0.25 plcc Q0 | 1 | frozen-v1 | +0.1443 [+0.1307, +0.1596] | [配对记录](<verification.log>) |
| FR post-attention λ0.5 plcc Q0 | 1 | R01-b4 | -0.0075 [-0.0132, -0.0024] | [配对记录](<verification.log>) |
| FR post-attention λ0.5 plcc Q0 | 1 | R01-b8 | -0.0061 [-0.0109, -0.0013] | [配对记录](<verification.log>) |
| FR post-attention λ0.5 plcc Q0 | 1 | frozen-v1 | +0.1431 [+0.1294, +0.1583] | [配对记录](<verification.log>) |
| NR mid-bridge λ0.5 plcc Q0 | 3 | R01-b4 | +0.0222 [+0.0163, +0.0283] | [配对记录](<paired_phase12_nr.json>) |
| NR mid-bridge λ0.5 plcc Q0 | 3 | R01-b8 | +0.0103 [+0.0057, +0.0155] | [配对记录](<paired_phase12_nr.json>) |
| NR mid-bridge λ0.5 plcc Q0 | 3 | frozen-v1 | +0.1044 [+0.0930, +0.1166] | [配对记录](<paired_phase12_nr.json>) |
| NR mid-bridge-layer4 λ0.5 plcc Q0 | 1 | R01-b4 | +0.0216 [+0.0152, +0.0281] | [配对记录](<verification.log>) |
| NR mid-bridge-layer4 λ0.5 plcc Q0 | 1 | R01-b8 | +0.0097 [+0.0047, +0.0150] | [配对记录](<verification.log>) |
| NR mid-bridge-layer4 λ0.5 plcc Q0 | 1 | frozen-v1 | +0.1037 [+0.0922, +0.1162] | [配对记录](<verification.log>) |
| NR post-attention λ0.15 plcc Q0 | 1 | R01-b4 | +0.0025 [-0.0019, +0.0071] | [配对记录](<verification.log>) |
| NR post-attention λ0.15 plcc Q0 | 1 | R01-b8 | -0.0094 [-0.0141, -0.0046] | [配对记录](<verification.log>) |
| NR post-attention λ0.15 plcc Q0 | 1 | frozen-v1 | +0.0847 [+0.0745, +0.0952] | [配对记录](<verification.log>) |
| NR post-attention λ0.25 plcc Q0 | 1 | R01-b4 | +0.0029 [-0.0015, +0.0072] | [配对记录](<verification.log>) |
| NR post-attention λ0.25 plcc Q0 | 1 | R01-b8 | -0.0090 [-0.0135, -0.0045] | [配对记录](<verification.log>) |
| NR post-attention λ0.25 plcc Q0 | 1 | frozen-v1 | +0.0850 [+0.0747, +0.0957] | [配对记录](<verification.log>) |
| NR post-attention λ0.5 pairwise Q0 | 1 | R01-b4 | +0.0015 [-0.0034, +0.0062] | [配对记录](<verification.log>) |
| NR post-attention λ0.5 pairwise Q0 | 1 | R01-b8 | -0.0104 [-0.0160, -0.0049] | [配对记录](<verification.log>) |
| NR post-attention λ0.5 pairwise Q0 | 1 | frozen-v1 | +0.0836 [+0.0739, +0.0938] | [配对记录](<verification.log>) |
| NR post-attention λ0.5 plcc Q0 | 3 | R01-b4 | +0.0056 [+0.0014, +0.0099] | [配对记录](<paired_phase11_nr.json>) |
| NR post-attention λ0.5 plcc Q0 | 3 | R01-b8 | -0.0063 [-0.0105, -0.0021] | [配对记录](<paired_phase11_nr.json>) |
| NR post-attention λ0.5 plcc Q0 | 3 | frozen-v1 | +0.0877 [+0.0774, +0.0984] | [配对记录](<paired_phase11_nr.json>) |
| NR post-attention λ0.5 plcc Q0 裁切 | 1 | R01-b4 | -0.0074 [-0.0131, -0.0019] | [配对记录](<verification.log>) |
| NR post-attention λ0.5 plcc Q0 裁切 | 1 | R01-b8 | -0.0193 [-0.0262, -0.0126] | [配对记录](<verification.log>) |
| NR post-attention λ0.5 plcc Q0 裁切 | 1 | frozen-v1 | +0.0748 [+0.0646, +0.0853] | [配对记录](<verification.log>) |
| NR post-attention λ0.5 plcc Q64 | 1 | R01-b4 | +0.0018 [-0.0024, +0.0060] | [配对记录](<verification.log>) |
| NR post-attention λ0.5 plcc Q64 | 1 | R01-b8 | -0.0100 [-0.0151, -0.0049] | [配对记录](<verification.log>) |
| NR post-attention λ0.5 plcc Q64 | 1 | frozen-v1 | +0.0840 [+0.0738, +0.0941] | [配对记录](<verification.log>) |

## 训练约束与真实首步

逐次训练记录输入真批量、梯度驱动的参数变化、优化器衰减排除检查、冻结参数、全部缓冲区、53 个 BatchNorm 及未使用的解码器自注意力。FR 中段的 5 级门控各含 3 个卷积权重。后段训练按协议冻结这些卷积。

| 运行 | 首批图数 | 有更新的解冻组 | FR 门控首步更新 | 53 BN / 冻结参数 | 首步记录 | 选中轮次 / 已跑轮次 |
| --- | ---: | ---: | ---: | --- | --- | --- |
| fr-mid-bridge-l15-q0-plcc-crop-ref05-s20261120 | 32 | 6 | 15/15 | 已核 | [通过](<runs/fr-mid-bridge-l15-q0-plcc-crop-ref05-s20261120/gradient_smoke.json>) | [13 ema / 16](<runs/fr-mid-bridge-l15-q0-plcc-crop-ref05-s20261120/dev_trace.json>) |
| fr-mid-bridge-l15-q0-plcc-crop-ref05-s20261121 | 32 | 6 | 15/15 | 已核 | [通过](<runs/fr-mid-bridge-l15-q0-plcc-crop-ref05-s20261121/gradient_smoke.json>) | [15 ema / 16](<runs/fr-mid-bridge-l15-q0-plcc-crop-ref05-s20261121/dev_trace.json>) |
| fr-mid-bridge-l15-q0-plcc-crop-ref05-s20261122 | 32 | 6 | 15/15 | 已核 | [通过](<runs/fr-mid-bridge-l15-q0-plcc-crop-ref05-s20261122/gradient_smoke.json>) | [12 ema / 16](<runs/fr-mid-bridge-l15-q0-plcc-crop-ref05-s20261122/dev_trace.json>) |
| fr-mid-bridge-l15-q0-plcc-crop-s20261120 | 32 | 6 | 15/15 | 已核 | [通过](<runs/fr-mid-bridge-l15-q0-plcc-crop-s20261120/gradient_smoke.json>) | [14 ema / 16](<runs/fr-mid-bridge-l15-q0-plcc-crop-s20261120/dev_trace.json>) |
| fr-mid-bridge-l15-q0-plcc-crop-s20261121 | 32 | 6 | 15/15 | 已核 | [通过](<runs/fr-mid-bridge-l15-q0-plcc-crop-s20261121/gradient_smoke.json>) | [15 ema / 16](<runs/fr-mid-bridge-l15-q0-plcc-crop-s20261121/dev_trace.json>) |
| fr-mid-bridge-l15-q0-plcc-crop-s20261122 | 32 | 6 | 15/15 | 已核 | [通过](<runs/fr-mid-bridge-l15-q0-plcc-crop-s20261122/gradient_smoke.json>) | [11 ema / 16](<runs/fr-mid-bridge-l15-q0-plcc-crop-s20261122/dev_trace.json>) |
| fr-post-attention-l15-q0-pairwise-s20261120 | 32 | 3 | — | 已核 | [通过](<runs/fr-post-attention-l15-q0-pairwise-s20261120/gradient_smoke.json>) | [19 raw / 24](<runs/fr-post-attention-l15-q0-pairwise-s20261120/dev_trace.json>) |
| fr-post-attention-l15-q0-plcc-crop-s20261120 | 32 | 3 | — | 已核 | [通过](<runs/fr-post-attention-l15-q0-plcc-crop-s20261120/gradient_smoke.json>) | [23 raw / 24](<runs/fr-post-attention-l15-q0-plcc-crop-s20261120/dev_trace.json>) |
| fr-post-attention-l15-q0-plcc-crop-s20261121 | 32 | 3 | — | 已核 | [通过](<runs/fr-post-attention-l15-q0-plcc-crop-s20261121/gradient_smoke.json>) | [24 raw / 24](<runs/fr-post-attention-l15-q0-plcc-crop-s20261121/dev_trace.json>) |
| fr-post-attention-l15-q0-plcc-crop-s20261122 | 32 | 3 | — | 已核 | [通过](<runs/fr-post-attention-l15-q0-plcc-crop-s20261122/gradient_smoke.json>) | [23 raw / 24](<runs/fr-post-attention-l15-q0-plcc-crop-s20261122/dev_trace.json>) |
| fr-post-attention-l15-q0-plcc-s20261120 | 32 | 3 | — | 已核 | [通过](<runs/fr-post-attention-l15-q0-plcc-s20261120/gradient_smoke.json>) | [21 ema / 24](<runs/fr-post-attention-l15-q0-plcc-s20261120/dev_trace.json>) |
| fr-post-attention-l15-q64-plcc-s20261120 | 32 | 3 | — | 已核 | [通过](<runs/fr-post-attention-l15-q64-plcc-s20261120/gradient_smoke.json>) | [23 raw / 24](<runs/fr-post-attention-l15-q64-plcc-s20261120/dev_trace.json>) |
| fr-post-attention-l25-q0-plcc-s20261120 | 32 | 3 | — | 已核 | [通过](<runs/fr-post-attention-l25-q0-plcc-s20261120/gradient_smoke.json>) | [21 ema / 24](<runs/fr-post-attention-l25-q0-plcc-s20261120/dev_trace.json>) |
| fr-post-attention-l50-q0-plcc-s20261120 | 32 | 3 | — | 已核 | [通过](<runs/fr-post-attention-l50-q0-plcc-s20261120/gradient_smoke.json>) | [20 ema / 24](<runs/fr-post-attention-l50-q0-plcc-s20261120/dev_trace.json>) |
| nr-mid-bridge-l50-q0-plcc-s20261120 | 32 | 6 | — | 已核 | [通过](<runs/nr-mid-bridge-l50-q0-plcc-s20261120/gradient_smoke.json>) | [13 ema / 16](<runs/nr-mid-bridge-l50-q0-plcc-s20261120/dev_trace.json>) |
| nr-mid-bridge-l50-q0-plcc-s20261121 | 32 | 6 | — | 已核 | [通过](<runs/nr-mid-bridge-l50-q0-plcc-s20261121/gradient_smoke.json>) | [12 ema / 16](<runs/nr-mid-bridge-l50-q0-plcc-s20261121/dev_trace.json>) |
| nr-mid-bridge-l50-q0-plcc-s20261122 | 32 | 6 | — | 已核 | [通过](<runs/nr-mid-bridge-l50-q0-plcc-s20261122/gradient_smoke.json>) | [12 ema / 16](<runs/nr-mid-bridge-l50-q0-plcc-s20261122/dev_trace.json>) |
| nr-mid-bridge-layer4-l50-q0-plcc-s20261120 | 32 | 7 | — | 已核 | [通过](<runs/nr-mid-bridge-layer4-l50-q0-plcc-s20261120/gradient_smoke.json>) | [1 ema / 7](<runs/nr-mid-bridge-layer4-l50-q0-plcc-s20261120/dev_trace.json>) |
| nr-post-attention-l15-q0-plcc-s20261120 | 32 | 3 | — | 已核 | [通过](<runs/nr-post-attention-l15-q0-plcc-s20261120/gradient_smoke.json>) | [23 raw / 24](<runs/nr-post-attention-l15-q0-plcc-s20261120/dev_trace.json>) |
| nr-post-attention-l25-q0-plcc-s20261120 | 32 | 3 | — | 已核 | [通过](<runs/nr-post-attention-l25-q0-plcc-s20261120/gradient_smoke.json>) | [23 raw / 24](<runs/nr-post-attention-l25-q0-plcc-s20261120/dev_trace.json>) |
| nr-post-attention-l50-q0-pairwise-s20261120 | 32 | 3 | — | 已核 | [通过](<runs/nr-post-attention-l50-q0-pairwise-s20261120/gradient_smoke.json>) | [24 raw / 24](<runs/nr-post-attention-l50-q0-pairwise-s20261120/dev_trace.json>) |
| nr-post-attention-l50-q0-plcc-crop-s20261120 | 32 | 3 | — | 已核 | [通过](<runs/nr-post-attention-l50-q0-plcc-crop-s20261120/gradient_smoke.json>) | [21 raw / 24](<runs/nr-post-attention-l50-q0-plcc-crop-s20261120/dev_trace.json>) |
| nr-post-attention-l50-q0-plcc-s20261120 | 32 | 3 | — | 已核 | [通过](<runs/nr-post-attention-l50-q0-plcc-s20261120/gradient_smoke.json>) | [21 raw / 24](<runs/nr-post-attention-l50-q0-plcc-s20261120/dev_trace.json>) |
| nr-post-attention-l50-q0-plcc-s20261121 | 32 | 3 | — | 已核 | [通过](<runs/nr-post-attention-l50-q0-plcc-s20261121/gradient_smoke.json>) | [23 raw / 24](<runs/nr-post-attention-l50-q0-plcc-s20261121/dev_trace.json>) |
| nr-post-attention-l50-q0-plcc-s20261122 | 32 | 3 | — | 已核 | [通过](<runs/nr-post-attention-l50-q0-plcc-s20261122/gradient_smoke.json>) | [22 raw / 24](<runs/nr-post-attention-l50-q0-plcc-s20261122/dev_trace.json>) |
| nr-post-attention-l50-q64-plcc-s20261120 | 32 | 3 | — | 已核 | [通过](<runs/nr-post-attention-l50-q64-plcc-s20261120/gradient_smoke.json>) | [24 raw / 24](<runs/nr-post-attention-l50-q64-plcc-s20261120/dev_trace.json>) |

本批实测配置的 Smooth L1 beta 为 0.1，训练真批量为 32。从基准学习率的 0.1 倍开始预热，预热占优化步数的 0.1，随后余弦退火。EMA 衰减系数为 0.995，训练精度为 bf16，开发集精度为 fp32。逐项超参及同步几何增强开关可在候选 CSV 与各运行协议中核对。

程序化 CPU 输入的门控机制验证中，梯度驱动变化的卷积权重数为 transfer 0/15，zero-last 5→15/15，kadid 15/15。[核验记录](<gate_probe_cpu.json>)

CUDA 确定性池化修补在 8 个已测尺寸和数据类型组合中，有 8 个组合的前向和反向结果均逐位相同。[核验记录](<real-smoke/pooling-cuda.json>)

独立的 kadid 中段初始化在 32 张真实训练图上有 15/15 个门控卷积获梯度更新，通过首步约束。[核验记录](<real-smoke/fr-kadid-gradient.json>)

独立的 zero-last 中段初始化在 32 张真实训练图上有 5/15 个门控卷积获梯度更新，未通过首步约束。[核验记录](<real-smoke/fr-zero-last-gradient.json>)

独立的 transfer 中段初始化在 32 张真实训练图上有 0/15 个门控卷积获梯度更新，未通过首步约束。[核验记录](<real-smoke/fr-transfer-gradient.json>)

完整的文件摘要和重采样记录见[核验日志](<verification.log>)。
