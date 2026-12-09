# Stage 3 全谱复验

`full.py` 按已有门禁选择记录锁定方案，按源图、风格和档位渲染 2,880 张图，完整渲染结束后写入 `stage3_kodak24/manifest.csv`。在研究机的 A7 工作目录执行如下命令完成评分与出图。

```sh
bash stage3/analyze.sh
```

默认使用 `/root/a7`、冻结环境 `/tmp/a5-nr-env/bin/python` 与 CPU 评分。可用 `A7_WORK` 指定工作目录，设置 `A7_EVAL_DEVICE=cuda` 可在显存充足时执行 GPU 评分。输入还包括 Stage 0 原生指标表、`archive_frozen.csv` 和 `inputs/benchmark_005_to_220_frontiers.csv`。所有输出置于 `stage3_kodak24/`。

评分前复验先导门禁及其输入指纹、全量清单、真实包字节数和独立解码记录，并逐图校验接收回执、输出 SHA-256、成对原图、锁定调度与 30 步时间网格。每档 240 张图调用 A6 冻结评估器的三个独立工作进程，并调用与 Stage 0 相同的原生尺寸指标。各档保留中间表、权重校验及进程回执。重跑时复用匹配当前输入和评分代码 SHA-256 的完整档位。原来的亮度 MS-SSIM 和 RGB MS-SSIM 各占一列。

| 产物 | 用途 |
| --- | --- |
| `a7_kodak24_points.csv`、`scoring_receipt.json` | 逐图指标、输入与输出绑定、逐档评分回执哈希 |
| `a7_kodak24_summary_by_point.csv` | 静态与 A7 各 12 档的真实码率、指标均值和区间 |
| `a7_kodak24_monotonicity_audit.json` | 66 对档位的配对差与严格改善率、相对静态的净增益、逐风格统计、240 条轨迹的 Spearman 相关、风格冲突率与四项护栏 |
| `fig_a7_01_full_reference_vs_baseline` | DINOv2 spatial mix、LPIPS、CLIP-I、PSNR、SSIM、DISTS，300 dpi PNG 与矢量 PDF |
| `fig_a7_02_style_nr_guardrail` | 目标风格 R03、CSD Top-1、TOPIQ-NR、LIQE，以及升至各档时的条件风格冲突率，PNG 与 PDF |
| `fig_a7_03_visual_comparison_kodim03_kodim23.png` | 五档并排对比。预设 kodim03 的油画和折纸、kodim23 的矢量和卡通四种情形，同列展示静态和 A7 |
| `a7_codec_budgets.csv`、`fig_a7_04_codec_budgets` | 与 VTM 4:4:4、MBT2018、Cheng2020 的预算比较，PNG 与 PDF |

区间采用源内十风格等权、源间等权的 24 源聚类 bootstrap，10,000 次，种子 20261208。配对比较在每次重抽时保留同源全部档位与风格。严格改善时平局计零。条件冲突率的分母是同源同风格 DINO-mix 随码率改善的配对数，分子是其中目标风格 R03 下降的配对数。预算图在每个预算仅比较 24 源都满足最大实际 bpp 的设置，沿用 A6 的最高平均 DINO-mix 选择规则，在其它指标上引用同一设置。
