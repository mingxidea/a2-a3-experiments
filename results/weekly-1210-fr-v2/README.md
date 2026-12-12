# 第一任务 V2 开发集审阅

本轮用三个开发源分别检验两个问题。路线 A 保持原始码流，改变 30 步解码中的内容和风格权重。路线 B 保持各档的字节上限，将部分预算分给空间锚点，再从锚点生成风格图。两条路线共用 S0 和 Early 对照。比较按源图、风格、码率逐格配对，开发源为 kodim03、kodim13、kodim23。

**推荐 E3 作为下一阶段的接收端候选。** 三个 E 候选中，仅 E3 通过开发集选优。冻结该方案后，在独立的 kodim04、kodim09、kodim18 上验证 4 种风格、12 个档位共 144 张。R015→R220 的 PSNR 增幅为 3.336 dB，DINO 增幅为 0.14117，LPIPS 降幅为 0.07035，分别比 Early 多 1.302 dB、0.01686、0.02743。留出集四项平均护栏全部通过。每张输出的 RGB PSNR 均已从原始 PNG 重算，与正式评分的最大差为 1.78×10⁻¹⁵ dB。[留出集正式结果](route-a-holdout-gate.json) · [144 张像素复算](route-a-holdout-psnr-replay.csv)

三个留出源的 PSNR 端点增幅均超过 Early，但效果存在源间差异。kodim04 的内容保真提升最大，风格 R03 比 S0 低 0.034，CSD 命中率低 8.33 个百分点；kodim18 的 DINO 端点增幅比 Early 低 0.00454。下一轮值得验证的是 kodim04 这类内容增益与风格损失同时出现的场景。本轮开发与留出各用三个源，日后扩大样本时应继续保留逐源风格结果。[留出集逐源对照](route-a-holdout-source-comparison.csv)

| 开发实验 | 证据与结论 |
| --- | --- |
| 路线 B，两个噪声档各 48 图 | 对 S0 的平均 RGB PSNR，σ=0.85 增加 6.44 dB，σ=0.90 增加 4.80 dB。从 R015 加到 R220，两组仅增加 0.52 和 0.12 dB，对照 Early 增加 1.43 dB。冻结评分中，四项门槛分别通过 0/4、2/4。后者通过了两项通用画质门槛，目标风格识别仍从 S0 的 39/48 降到 24/48。两档均停止扩样。[双噪声档完整审阅](A3R5-stage-review.md) |
| 路线 A，三个 E 调度各 60 图 | E3 的 PSNR、DINO 增幅和 LPIPS 降幅为 1.879 dB、0.12971、0.09903，Early 对应为 1.432 dB、0.09907、0.07030。相对 S0，E3 的 CSD 命中率持平。E1 的 CSD 命中率下降 5 个百分点，E2 下降 15 个百分点且 R03 下降 0.0343。[开发集门槛结果](route-a-gate.json) · [逐格对照](route-a-paired-images.csv) · [各源审阅](route-a-stage-review.md) |
| T2 原码流复用，两个调度各 60 图 | 恢复原始码流后完成零重训复测。对 E3 的 48 个有内容码流，只替换为 T2 时，PSNR 再提高 0.320 dB，CSD 命中率下降 8.33 个百分点。12 个纯文本对照的 PNG 哈希全部相同。T2+E3 对 S0 的 R03 与 CSD 均越过允许降幅。T2+Early 的三项端点改善超过 Early，但 CSD 相对 S0 下降 3.33 个百分点。[五臂汇总](route-a-five-arm-summary.csv) · [同调度配对](route-a-t2-matched-schedules.csv) · [归档来源及哈希](T2-recovery.md) |

码包审核区分“同一预算上限”和“实际用掉的字节相等”。路线 B 两种噪声档解的是同一份物理码包，因此可以逐格直接比较。与 S0 或 Early 的比较为同档硬上限；每个实际码包都计入帧头、内容载荷、WebP 锚点和 6 字节风格请求。[逐包字节与哈希](a3r5-wire-audit.json)

联合比较以两个问题为准。其一是增加字节后输出能否更接近源图，联合检查 PSNR、DINO 和 LPIPS。其二是图像是否还能识别为目标风格，结合风格偏好、风格识别命中率、通用画质和视觉样例。六列拼图在两张源图、两个端点和四种风格下逐行展示同一组对照。全部 24 源扩样留待先导审阅。[联合码率曲线](fig_fr_v2_rd_comparison.png) · [六列视觉对照](fig_fr_v2_visual_compare_kodim03_kodim23.jpg) · [观察及图像核验](fig_fr_v2_observations.md)

同期的零内容错配实验和压缩画质复测分别见[内容对照报告](../weekly-1210-task4-controls/README.md)和[压缩配置全参考与无参考汇总](../weekly-1210-codecs/fixed-settings-with-nr.csv)。

留出 E3 的事后分档审阅见[均值对照图](progress-review/holdout-e3-by-rate.png)、[12 档逐档指标和相邻改善数](progress-review/holdout-rate-review.csv)及[绘图复现程序](progress-review/plot-holdout-e3-by-rate.py)。

[发布文件与复现范围](publication-notes.md)记录科学原件、来源和衍生材料。
