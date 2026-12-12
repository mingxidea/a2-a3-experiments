# Kodak24 内容传输对照

归档静态层采用 A7 Stage 0 原生空间尺寸 FR 表，与 A6 十风格冻结评分按源图、风格、码率、输出 PNG 哈希和参考 PNG 哈希匹配。每档均覆盖 24 源、10 种风格。均值先在每源内平均 10 个风格，95% CI 使用 24 源聚类 bootstrap，重复 10,000 次，种子 20261210。配对差以相同源和风格相减后再重采样源。

错配层对 18 个横图源和 6 个竖图源分别按 Kodak 编号排序。每个参考源使用本组下一个源的对应风格 R220 输出，末源回到首源。逐对校验错配源 ID、原始参考哈希、输出 PNG 归档哈希和尺寸。

独立纯风格层使用静态 S0 的 30 个原生时间步、CFG 4、alpha 0.65、风格增益 1。正向提示词仅使用冻结风格描述，初始化种子为 1000 加 Kodak 编号，内容向量全零。独立生成仅从源注册表取编号、宽和高。落盘请求 6 B，首次使用包另含风格库字段。

## 当前覆盖

- 240/240 错配对已完成全部 15 项指标。错配阶段原生 RGB PSNR 为 8.249 dB，95% CI [7.762, 8.726]，SSIM 为 0.2733，DINO_mix 为 0.1061。R_text 的原生 RGB PSNR 为 8.252 dB，SSIM 为 0.3006，DINO_mix 为 0.4158。R220 的均值分别为 9.055 dB、0.3087、0.4737。配对比较中，R_text 相对错配的 DINO_mix 增量为 +0.3097 [0.2526, 0.3613]，LPIPS 差为 −0.0370 [−0.0552, −0.0191]，PSNR 差为 +0.0027 dB [−0.3990, 0.4060]。R220 相对错配提高 +0.806 dB [0.413, 1.213]。
- 错配主表使用 Linux 冻结评测 240 对。Windows 备用表独立保存在 control4a_mismatch_windows_scores.csv，逐项差异及规范回执见 mismatch-linux-verification.json。
- 归档锚点 1,200 对均通过输出及参考哈希连接。R_text 的 240 个原始 CSD 分数从 GitHub A6 冻结逐图表提取，输出 PNG 和参考 PNG 的 SHA-256 以及 CSD Top-1 均逐对核验，均值 0.52293（95% CI [0.51109, 0.53471]）。Early 仅有开发与留出小面板，Kodak24 梯级使用静态 A3。
- 独立对照已完成 240/240 张，纯风格提示、种子、6 B 请求和图像哈希均已核验。参见逐图评分 control4a_indep_scores.csv 与视觉对照图 fig_task4_visual_examples.jpg。

## 四层比较

| 条件 | PSNR (dB) ↑ | SSIM ↑ | DINO_mix ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: |
| Control 4A-indep | 8.091 | 0.29394 | 0.06571 | 0.85426 |
| Control 4A-mismatch | 8.249 | 0.27335 | 0.10611 | 0.82636 |
| R_text | 8.252 | 0.30061 | 0.41578 | 0.78939 |
| A3 R220 | 9.055 | 0.30865 | 0.47374 | 0.76206 |

- 独立组与错配组的 DINO_mix 都远低于 R_text，且两组的 LPIPS 和 DISTS 都更高。两组间 PSNR（独立减错配 −0.159 dB，95% CI [−0.428, 0.121]）、DINO_cls、CSD 原始相似度和 R03 Selectivity 的配对区间跨零。这些指标可描述为差异未明确检出。本实验没有预设等价界值，区间跨零不足以判定等价。
- 两组多项指标存在方向明确的差异。独立组的 SSIM 增加 0.02059 [0.00346, 0.03873]，Y/RGB MS-SSIM 也更高，但 LPIPS 增加 0.02790 [0.01473, 0.04026]、DISTS 增加 0.06693 [0.05624, 0.07811]，DINO_mix 下降 0.04040 [−0.08686, −0.00431]，CLIP-I 下降 0.03879 [−0.07031, −0.01153]。独立组 CSD Top-1 高 9.17 pp，R03 高 0.07310，官方 TOPIQ-NR 低 0.04983，LIQE 低 0.64239，各自区间均排除零。
- R_text 对两个对照均提高 DINO_mix、DINO_cls 和 CLIP-I，并降低 DISTS 和 LPIPS。R220 在正确文本之上进一步提高 PSNR 0.8034 dB [0.6358, 0.9625] 和 DINO_mix 0.0580 [0.0440, 0.0733]，并降低 LPIPS 0.0273 [0.0224, 0.0326]。这些指标支持从风格先验到源图语义，再到视觉码流的内容保真梯级。PSNR 或风格、画质指标各有不同的排序，完整估计见 paired_comparisons.json。

## 运行入口

- render_independent.py 调用冻结 S0，保存输出、独立请求和生成凭据。
- evaluate_controls.py 的 prepare 验证原照和 R220 PNG 后生成错配清单。check-indep 核验独立控制的提示词、种子、零内容和落盘字节。fr 使用 Stage 0 的全参考指标。
- evaluate_ultralow.py --mode free 对两个清单单独评分。每次运行用不同的 A6_WORK，避免中间结果互相覆盖。随后使用 stitch 按 ID 并入 FR 结果，report 汇总各层。
- score_local.py 重用第 3 项已核验的 Windows 评分环境，对每个输出 PNG 和实际参考 PNG 的哈希对分别写缓存。stitch 的 --cache 会对当前清单完整命中的缓存启用合并。
- plot_controls.py 按期望哈希读取图像并生成五列拼图。


- finalize_controls.py 默认读取已同步的 work/weekly-1210-fr-v2/cloud/task4。用 --mismatch-only 先单独验收 Linux 错配并更新阶段汇总。两个面板齐备后无参数运行，会按实际 PNG 和参考 SHA-256 重新合并 Linux 分数，核对官方 NR 进程回执，更新汇总与拼图。Windows 备用表独立保存在 control4a_mismatch_windows_scores.csv。--prepare-only 只准备本地独立组评价清单。






