# Kodak24 全参考、无参考与风格评价图

五张图均提供 300 dpi PNG 和矢量 PDF。前三张横轴为风格已安装时的平均实际码率，第四张横轴为每张原图都必须满足的码率上限。

| 图 | 覆盖内容 | 下载 |
|---|---|---|
| 1. 全参考保真 | DINOv2 空间相似度、LPIPS、CLIP-I 共 12 档。PSNR、SSIM、DISTS 共 4 档。参考图均为对应的 Kodak 原照。 | [PNG](01_full_reference.png) · [PDF](01_full_reference.pdf) |
| 2. 无参考技术画质 | 官方 TOPIQ-NR、LIQE 共 12 档。QualiCLIP、Q-ReAlign 共 4 档。 | [PNG](02_no_reference.png) · [PDF](02_no_reference.pdf) |
| 3. 目标风格 | Style-TOPIQ-FR R03 风格头覆盖历史 8 档。Style-TOPIQ-NR R03 风格头及 CSD Top-1 覆盖全部 12 档。 | [PNG](03_target_style.png) · [PDF](03_target_style.pdf) |
| 4. 编码器比较 | A3、VTM、MBT2018、Cheng2020 Anchor 在 11 个共同预算下的内容保真与技术画质。 | [PNG](04_codec_budgets.png) · [PDF](04_codec_budgets.pdf) |
| 5. 自研 Style-TOPIQ-NR R03 | 12 档整体目标风格分与十种风格的逐档热图。 | [PNG](05_our_style_topiq_nr.png) · [PDF](05_our_style_topiq_nr.pdf) · [逐风格数据](05_our_style_topiq_nr.csv) |

全参考保真指标会计入风格化引起的构图、纹理与颜色变化。目标风格头衡量与指定风格的匹配程度。CSD Top-1 的纵轴为百分数，[数据表](metric_points.csv) 中保存的是 0 至 1 的比例。

前三图先在每个源内对 10 种风格等权，再对 24 个源等权。区间是以源为单位的 10,000 次 bootstrap，种子 20261208。历史四档为 R020、R055、R120 和 R160。图 4 在每个预算内采用对 24 源全部达标且平均 DINO 分最高的家族设置，沿用同一设置读取其他三项分数。[十二档汇总](../summary_12rate_full_spectrum.csv) · [四方法逐预算数据](../benchmark_005_to_220_frontiers.csv)

在包含 A4 和 A6 数据的仓库检出中，运行本目录的 `python gen_metric_figures.py` 可重新导出图 1 至 4。历史表使用 A4 冻结文件，并在绘图前核验 Git 对象 ID。

图 5 可通过本目录的 `python gen_style_topiq_nr.py` 重新导出。
