# 12.9–12.15 周计划第三项 · Kodak24 新压缩基线

研究问题是当每张原照只能传送数百字节时，现代神经编码器和生成式接收器分别能保留多少源图内容。沿用 A5 的 Kodak24 图源和完整文件口径，以 A7 的十二档 A3 结果作风格传输对照。A3 每个图源先对十个指定风格取均值。此处的参考图始终是原照。

五个新对照家族共 21 个固定设置、504 条逐图记录。本轮新编解码 LALIC、LIC-TCM、MS-ILLM、RDEIC 共 384 组，另核验 120 组 AEIC-SE 归档并锁定原实现从头重跑其中 24 组。504 张解码图均完成五项统一质量评价。两个硬预算下另生成 240 个带档位字节的选择包，这些包单独统计。

**结果入口**　[固定预算与同码率对照表](tables.md) · [码率–质量图](kodak24-rate-quality.png) · [矢量图](kodak24-rate-quality.pdf) · [同一张源图的重建示例](kodak01-reconstructions.png)

在 0.015 bpp 硬上限下，原尺寸的 AEIC-SE ft16 使用 0.00846 bpp 均值，DINOv2-Spatial 为 0.8210、LPIPS 为 0.2733。A3 R015 平均用 0.01499 bpp，两项对应为 0.4199 和 0.7886。就保存原照的语义与空间结构而言，单步生成式编解码器构成了比旧神经基线更强的对照。就指定风格的生成质量而言，本实验没有为这些原照编解码器提供风格请求。

RDEIC 提供了第二条独立的扩散基线。原生两步配置平均为 0.02446 bpp，DINO 为 0.8618；固定半分辨率后，平均降至 0.00739 bpp，DINO 为 0.7733。半分辨率下 24 图全部通过 R015，平均 PSNR 为 20.70 dB，比同预算 AEIC-SE ft16 的 20.17 dB 高约 0.53 dB，而后者的 DINO 更高。像素保真和语义相似度给出了不同排序。[RDEIC 两档原始结果](rdeic/combined-summary.csv) · [各固定设置统一评分](fixed-settings.csv)

实际文件也说明，用同一个档位处理所有图会浪费一部分可用预算。AEIC-SE 在 R015 可给 13 张图使用 ft8，其余 11 张回退到 ft16。把每图档位占用的 1 字节计入后，全部 24 张仍达标，DINO 均值提高到 0.8666、LPIPS 降到 0.2445。MS-ILLM 的 vlo2 只有一张图妨碍它进入 R015 固定设置主表；只在那张图回退到 vlo1，DINO 从 0.3280 提高到 0.4719。[逐图选档结果](rate-control/summary.csv)

以固定展示的第一张源图为例，AEIC-SE ft16 保留了两排门窗、红色百叶窗和石墙纹理，但局部窗格与石缝的形状会变化。LALIC 和 LIC-TCM 在相近的约 0.0083 bpp 下仍能画出门窗位置，缩放使墙面和窗格明显模糊。这个例子把语义结构与纹理真实性的差别具体化；图中的线条和纹理仍应对照原照判读。[Kodak 01 原照与解码图](kodak01-reconstructions.png)

## 冻结 Linux 无参考画质补测

五个新家族的 21 个配置共 504 张解码图，在冻结 Linux 环境中使用独立 CPU 进程重算官方 TOPIQ-NR 和 LIQE。两个进程各运行 504 次推理，PID 分别为 3686 和 5053。逐图核验解码 SHA-256、物理码包字节数和码率后，将两项 NR 分数并入固定设置的 FR 对比。A3 曲线沿用归档评分。两项 NR 反映通用画质，风格满足度仍使用目标风格评价。 [逐图分数](nr-supplement.csv) · [固定设置 FR＋NR 表](fixed-settings-with-nr.csv) · [曲线 PNG](kodak24-rate-quality-with-nr.png) · [曲线 PDF](kodak24-rate-quality-with-nr.pdf) · [正式回执](nr-supplement-receipt.json)

AEIC-SE ft4 在本轮 21 个已测配置中获得两项最高平均 NR 分数，平均码率为 0.02470 bpp，TOPIQ-NR 为 0.67683，LIQE 为 4.75493。ft8 在平均 0.01493 bpp 时的分数分别为 0.66247、4.69647，其最大包仍超出 R015。LALIC 和 LIC-TCM 的外部缩放配置能覆盖更低码率，所测 LIQE 均值接近 1.02。 [固定设置 FR＋NR 表](fixed-settings-with-nr.csv)

Linux 和 Windows 的 504 张图逐一按解码 SHA-256、来源、配置及实际码率配对。TOPIQ-NR 的平均绝对差为 8.07 × 10⁻⁸，最大绝对差为 2.98 × 10⁻⁷。LIQE 的平均绝对差为 6.93 × 10⁻⁷，最大绝对差为 4.53 × 10⁻⁶。正式结果采用 Linux 原始分数，Windows 表与回执保留供复查。 [Linux 原始评分](linux-nr-evidence/nr-supplement-linux.csv) · [Linux 原始回执](linux-nr-evidence/nr-supplement-linux.receipt.json) · [逐图核验汇总](linux-nr-evidence/linux-vs-windows-verification.json) · [Windows 备查](windows-nr/nr-supplement.csv)

## 实验设置与覆盖

| 家族 | 实测设置 | 研究用途 |
|---|---|---|
| [LALIC](lalic/README.md) | RWKV 原生 q1、q2，另测 q1 固定缩放，编码长边 112、128、160、192 像素 | 对照原生工作点和外部降采样造成的保真度变化 |
| [LIC-TCM](tcm/README.md) | Transformer–CNN 两个原生 MSE 权重，另测最低权重的 1/8、1/6、1/5 固定缩放 | 检验在所有源都满足极低预算时能够保留的内容 |
| [MS-ILLM](msillm/README.md) | 三个官方感知编码权重 vlo1、vlo2、q1 | 直接测量原尺寸感知编码工作点 |
| [AEIC-SE](aeic/README.md) | 五个单步生成式压缩权重，120 组归档逐项核验；ft8 另从编码开始独立复跑 | 对照极低码率下生成式接收端的原照重建能力 |
| [RDEIC](rdeic/README.md) | 作者 0.1 分片权重与 SD2.1 Base，两步采样，测原生与 1/2 双三次缩放 | 原生平均 0.02446 bpp，R015 达标 0/24、R020 达标 5/24；半分辨率平均 0.00739 bpp，最大 528 字节 |

现有 VTM 24.0、MBT2018 和 Cheng2020 Anchor 使用 A6 按固定设置汇总的历史数据。A3 分别保留接收端预装与首次发送两种口径。新编解码器均假定双方已共享该模型，表中传输成本包含实际包头及边信息。R015 和 R020 分别最多允许每张图 737 和 983 字节。[协议](protocol.md) · [历史固定设置原表](historical-settings.csv)

## 如何解读

1. **先看最大包，再看均值。** AEIC-SE ft8 平均 0.01493 bpp，最大 0.02183，两个硬上限都未通过。MS-ILLM vlo2 平均 0.00757 bpp，最大值也略超 0.015。固定设置的预算结论取决于 24 张图中最大的文件。[逐设置的最小、平均、最大码率及达标数](fixed-settings.csv)
2. **极低码率需要区分原生权重和额外缩放。** LALIC 原生 q1 和 LIC-TCM 原生最低权重的实测均值分别为 0.11694 和 0.16304 bpp。将输入缩小，两者都可以在 R015 实现全体达标；缩放的重建图回到原尺寸后再计分。两个 LALIC 原生点按作者的载荷和浮点图口径与官方 Kodak 报告相差均小于 0.001 dB。[LALIC 核验](lalic/README.md) · [LIC-TCM 核验](tcm/README.md)
3. **内容与风格需要各自的证据。** DINOv2-Spatial 衡量与原照的语义及空间特征一致性，PSNR/SSIM 衡量像素和局部结构，LPIPS 越低表示与原照的感知距离越小。A3 主动改变风格，原照重建方法没有被要求生成目标风格。判断 A3 的内容保持能力，可以引用本表；判断其风格是否到位，仍需目标风格评价或盲评。
4. **同一上限允许不同实际开销。** 主表是同一硬预算下的固定方案比较。另按同一源图真实码率比 ≤1.05 配对，报告匹配到的图数；只有匹配子集支持这个更严格的比较。A3 R015 和 R020 的首次发送成本都超出各自硬上限，低预算比较使用预装口径。[同预算配对差与源组区间](strict-budget-paired.csv) · [实际码率匹配覆盖](near-rate-coverage.csv)

### 让编码器按图使用剩余预算

另外测试了一种可执行的逐图选档规则。发送端尝试本家族的各候选配置，只按实测包长选择预算内最大的文件。它再写入 1 字节档位号，所以原包加上这 1 字节仍须达标。并列时使用冻结的档位表顺序。接收端重读新文件、解析档位，验证取出的熵流与此前该档独立解码的文件逐字节相同，再关联到该图的既有解码评分。这里复核了解封后的字节，未重新运行神经解码。该方法需要额外试编码时间；更长的码流也不保证更高的质量。汇总表和逐图新封装与固定设置主表分开存放。[逐家族实测结果](rate-control/summary.csv) · [逐图路由、完整包和内层指纹](rate-control/per-image.csv) · [发送与接收校验](rate_control.py)

## 复查与复现

各家族的逐图表包含源图、码流、解码图及 SHA-256。新的统一评分在 CPU 上执行，神经评价器使用 FP32。全体共用五个指标：原尺寸 RGB PSNR、高斯窗 SSIM、Y 通道 MS-SSIM、AlexNet LPIPS、DINOv2-Spatial。后者组合类别特征、4×4 空间特征和低分位局部相似度。LIC-TCM 编解码器自己的 RGB MS-SSIM 留在原始表中。比较脚本重新读取三类文件、核验实际字节及尺寸，并要求每个设置恰好覆盖 24 个不同的 Kodak 图源。数据表中的空格表示该项缺少统一数值。同一数据集上选档所得区间仅反映源图差异。[评分脚本](score_panel.py) · [比较脚本](compare.py) · [比较输入与 SHA-256](comparison-inputs.csv)

在工作区根目录用当前项目的 Python 3.11 环境运行各家族 README 的命令，再用统一评分脚本生成各家族的 `unified-scores.csv`。汇总时以 [输入清单](comparison-inputs.csv) 中的新家族评分表为实参，依次运行 `compare.py`、`report.py`、`plot.py` 和 `example.py`（后者同样接收各家族评分表）。

MRT 的官方仓库提供熵码评测入口，检索到的仓库树和发行页未提供所需的训练后 Stage-2 权重。PerCo 有基于 Stable Diffusion 的独立实现。本轮只把落盘且经解码核验的工作点纳入数表。MLIC++、CAM、独立 PerCo 等候选仍可在相同协议上扩展。[MRT 检索记录](lalic/mrt-availability.json) · [独立 PerCo 实现](https://github.com/Nikolai10/PerCo)

## GitHub 发布内容

此目录包含全部报告、逐图评分、码率对照、图表和复核记录，并附 504 个设置码包与 240 个逐图选档码包。LALIC 码包、运行脚本和对照用的 A7 冻结逐图评分沿用仓库相对路径。接收端权重、第三方依赖和批量解码 PNG 由各家族的复现说明管理。仓库内的重建图合集可直接查看。要从头重算依赖 PNG 的指标，先按各家族说明恢复运行环境并解码；AEIC 的锁定复跑使用原归档环境。先前的最终核验回执对应原实验工作区。
