# Kodak24 八档指标覆盖与逐图复核

固定提交 `cf68630` 的八档共 1,920 张输出，每档 24 个源图 × 10 种目标风格。全部输出图共 1,920 个不同 SHA-256，原始参考共 24 个不同 SHA-256。下表列出每档有可验证逐图结果的图数。[八档逐图合并表](kodak24_8rate_full_metrics.csv) · [逐指标、逐码率计数](metric_coverage_8rate.csv)

| 指标 | 旧四档原归档 | 新四档原归档 | 本轮旧四档 | 本轮新四档 |
|---|---:|---:|---:|---:|
| DINOv2 CLS、项目 NR R01 十画像、FR R02 十画像及内容头 | 240 | 240 | 240 | 240 |
| 官方 TOPIQ-NR、LPIPS-Alex v0.1、LIQE、CLIP-I | 240 | 0 | 240 | 240 |
| CSD 目标风格余弦和目标名次 | 240 | 0 | 240 | 240 |
| PSNR、SSIM、MS-SSIM、DISTS、QualiCLIP、Q-Realign | 240 | 0 | 240 | 0 |
| DINOv2 4×4 空间余弦、原始 patch 余弦第 20 百分位及合成分 | 0 | 0 | 240 | 240 |
| DreamSim | 0 | 0 | 0 | 0 |

历史四档为 R020、R055、R120、R160，新增四档为 R015、R035、R080、R220。覆盖核查按 `(id, image_sha256, reference_sha256)` 对齐八档表和历史技术评分表。对归档中的各指标还按旧工作进程的协议、图像 SHA 及该指标所需的参考 SHA 或目标风格，查验固定提交中的缓存。八档项目偏好头的每一行都有十个有限分数。旧技术表的 `style_topiq_fr_v2` 列为空，冻结的 v1 结果单独计数。已有 DINOv2 列取最后一层 CLS 余弦。4×4 patch 比较对应位置的特征，另行统计。[八档原表](https://github.com/mingxidea/a2-a3-experiments/blob/cf686308fca429bbd9e042c56f3af7f981dcfe65/kodak24-lowrate/results/%E5%85%AB%E6%A1%A3%E9%80%90%E5%9B%BE%E8%AF%84%E5%88%86.csv) · [历史技术评分表](https://github.com/mingxidea/a2-a3-experiments/blob/cf686308fca429bbd9e042c56f3af7f981dcfe65/results/A3/kodak24-new10/a3_kodak24_points.csv) · [历史进程与权重回执](https://github.com/mingxidea/a2-a3-experiments/blob/cf686308fca429bbd9e042c56f3af7f981dcfe65/results/A3/kodak24-new10/evaluation/metric-provenance.json)

## 五项技术指标

八档比较使用同一主机上各项指标的 CPU 结果。合并表中，`official_topiq_nr_cpu` 与 `liqe_cpu` 分别是官方 TOPIQ-NR、LIQE 对输出图的质量估计。`lpips_cpu` 越低，输出与原图的感知距离越小。`clip_i_cpu` 越高，二者的 CLIP 图像嵌入越接近。`csd_cpu` 衡量输出与目标风格中心的余弦相似度，`target_rank_cpu` 是该风格中心的名次。[逐图合并表](kodak24_8rate_full_metrics.csv) · [LPIPS 回执](lpips_unified_receipt.json) · [LIQE 回执](liqe_receipt.json) · [CLIP-I 回执](clip_i_receipt.json) · [CSD 回执](csd_receipt.json)

| 目标 bpp | 官方 TOPIQ-NR ↑ | LPIPS ↓ | LIQE ↑ | CLIP-I ↑ | CSD 目标余弦 ↑ | CSD 目标首位 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.015 | 0.622297 | 0.788587 | 4.042292 | 0.702366 | 0.521689 | 168/240（70.0%） |
| 0.020 | 0.624626 | 0.787716 | 4.048249 | 0.701258 | 0.523313 | 169/240（70.4%） |
| 0.035 | 0.627387 | 0.785891 | 4.068903 | 0.702629 | 0.525090 | 173/240（72.1%） |
| 0.055 | 0.632625 | 0.780516 | 4.161761 | 0.706401 | 0.527967 | 176/240（73.3%） |
| 0.080 | 0.639572 | 0.773976 | 4.192072 | 0.713377 | 0.528256 | 176/240（73.3%） |
| 0.120 | 0.646137 | 0.765953 | 4.233562 | 0.719371 | 0.526728 | 174/240（72.5%） |
| 0.160 | 0.648946 | 0.763664 | 4.232531 | 0.719575 | 0.528129 | 177/240（73.8%） |
| 0.220 | 0.651800 | 0.762061 | 4.232708 | 0.719998 | 0.528421 | 181/240（75.4%） |

CSD 评分使用冻结的 CSD ViT-L/14。对输出 PNG 做 RGB 转换，用双三次插值将短边缩放到 224，再取中央 224×224 并使用历史 CLIP 通道均值与标准差。取 768 维风格投影、归一化，分别与项目冻结的 22 个单位风格向量做点积。`target_rank_cpu = 1 + 严格大于目标风格余弦的中心数量`，并列相似度共享名次。Kodak24 测试十种目标风格，每张图的排名仍涵盖全部 22 类。CSD 权重经 SHA-256 校验，原型从项目 `a2a3-008.zip` 恢复，整包和包内 `centers.npz` 分别匹配历史清单。[官方固定权重版本](https://huggingface.co/tomg-group-umd/CSD-ViT-L/tree/5bc26a6fb0487f3f00a2a7313135103a005b1b67) · [项目原型分卷](https://github.com/mingxidea/a2-a3-experiments/releases/tag/a2-a3-20261202) · [逐文件清单](../../../FILES.csv) · [历史评分入口](https://github.com/mingxidea/a2-a3-experiments/blob/cf686308fca429bbd9e042c56f3af7f981dcfe65/experiments/codec_demo/edition_style_eval.py)

在旧四档的 960 张图上，本轮 CSD 与归档的平均绝对差为 0.000000290，最大为 0.000007093。目标名次逐图一致的有 960/960 张，首位归属改变 0 张。先冷启动的 40 个旧样本覆盖全部 24 个来源和十种目标风格，再由独立进程复算，每个样本的 CSD 与名次均逐项相同。[1,920 张 CSD 与逐图名次](csd_eight_rates.csv) · [40 张旧样本独立对照](csd_controls.csv)

LIQE 旧四档 960 张的平均绝对复算差为 0.000585，最大为 0.016253，秩相关为 0.999995。CLIP-I 的平均绝对复算差为 0.000090，最大为 0.000827。两个指标各自保留历史分和本机分，可按相同输出与参考摘要复核。[LIQE 八档逐图数据](liqe_eight_rates.csv) · [CLIP-I 八档逐图数据](clip_i_eight_rates.csv) · [LPIPS 八档逐图数据](lpips_eight_rates.csv)

## DINOv2 空间内容相似度

原图和输出图均经过固定 DINOv2-Base/14 处理器。先按比例将短边缩到 256 像素，再取中央 224×224 区域并使用 ImageNet 均值与标准差归一化。空间评分覆盖该中央裁切区域。最后一层有一个 CLS 和 16×16 个图像 patch。全图语义分 `dino_cls` 取两个 CLS 向量的余弦。计算 `dino_patch4x4_mean` 时，先将每张图的原始 patch 向量按位置面积平均到 4×4，对每个单元做 L2 归一化，再平均参考图与输出图在 16 个对应位置的余弦。逐图表保留全部 16 个单元的值。另列 `dino_patch_p20`，记录原始 256 对位置余弦的第 20 百分位，以及固定合成分 `dino_mix = 0.50 × CLS + 0.35 × 4×4 均值 + 0.15 × patch 第 20 百分位`。[空间特征定义](../phase1-topiq-r03/fr_r03_features.py) · [逐图评分程序](fill_dinov2_spatial.py)

| 目标 bpp | 同机 CLS | 4×4 空间均值 | 原始 patch 第 20 百分位 | 合成分 |
|---:|---:|---:|---:|---:|
| 0.015 | 0.458622 | 0.481829 | 0.146496 | 0.419926 |
| 0.020 | 0.460804 | 0.482978 | 0.146979 | 0.421491 |
| 0.035 | 0.468405 | 0.487462 | 0.147745 | 0.426976 |
| 0.055 | 0.483814 | 0.497437 | 0.151320 | 0.438708 |
| 0.080 | 0.502179 | 0.510663 | 0.156384 | 0.453279 |
| 0.120 | 0.523807 | 0.525128 | 0.161147 | 0.469870 |
| 0.160 | 0.523559 | 0.526068 | 0.162242 | 0.470240 |
| 0.220 | 0.528105 | 0.529011 | 0.163584 | 0.473744 |

空间余弦均值在 0.015 至 0.120 bpp 间增加 0.043299，从 0.120 到 0.220 bpp 又增加 0.003883。八档使用相同的 240 个源图与目标风格组合。全量 1,920 个 CLS 与各自归档值的平均绝对差为 0.000000330，最大为 0.000001967，均在预设的 0.00002 之内。另以旧评分方式将原图和输出图一同输入模型，对 24 个来源各取一张，覆盖八档与十种风格，每档三张。与本次按来源复用参考向量的 CPU 结果相比，所有控制图的 CLS 差值均为零。每张原图与自身对照，所有分项的最低相似度为 0.99999970。[八档逐图数据与格点值](dino_spatial_eight_rates.csv) · [权重、处理器、控制样本与逐档误差回执](dino_spatial_receipt.json)

最低两档中，240 对同源同风格的输出有 149 对在 0.020 bpp 的空间余弦更高。相对 0.015 bpp，均值增加 0.001149，按来源配对重采样的 95% 区间为 [−0.000116, 0.002417]。从 0.120 到 0.220 bpp，142 对上升，均值差的区间为 [0.000402, 0.007104]。计算时先在每个源图内平均十种目标风格的差值，再对按文件名排序的 24 个源图有放回抽样 20,000 次，取均值分布的 2.5% 和 97.5% 分位数。两次比较复用相同的 NumPy PCG64 随机索引，种子为 `20261206`，区间为逐项估计。[对应逐图数据](dino_spatial_eight_rates.csv)

## 同一环境下的官方 TOPIQ-NR

旧四档归档均分按 R020、R055、R120、R160 依次为 0.624667、0.632675、0.646232、0.649030，各档同机复算均分列在上表。

先用 8 张历史图做独立冷启动复核，含横图、竖图及全部旧档位。最大绝对差为 0.00054836，超过预先设定的 0.00002。随后又用同一 CPU 工作进程设置推理全部新旧图。与旧归档逐一配对的 960 个分数，平均绝对差 0.00018632，95% 绝对差分位数 0.00044133，最大绝对差 0.00078827，Spearman 相关为 0.9999872。同源同风格八档共有 6,720 对比较。若混用旧档案分和新 CPU 分，其中 10 对的排序会与全量 CPU 结果相反。用于八档比较的列为 `topiq_nr`，`historical_topiq_nr` 保存旧四档原值。[1,920 张同机评分](official_topiq_nr_8rate.csv) · [8 张旧图对照](official_topiq_nr_controls.csv) · [推理及一致性回执](official_topiq_nr_receipt.json)

## 复现设置

评分直接执行 `cf68630` 的 `results/A3/rd-k32768/score.py --worker topiq_nr`。程序先校验原评分器、两份辅助模块和官方 KonIQ ResNet50 权重 SHA-256，随后对新旧评分分别启动隔离的 CPU 子进程。每张图按原尺寸和原方向用 Pillow 转为 RGB，按 `[1,3,H,W]` 输入 `float32 / 255`。PyIQA 的 `topiq_nr` 使用标量官方头、单次全图前向和 `backbone_pretrain=False`。参考图 SHA 同步验证，进入该 NR 网络的输入是风格化输出图。旧回执提供评分器协议、权重摘要和图像清单。历史数值与本次 CPU 分之间的微小差异无法仅据这些字段定位到具体硬件或库。[原始评分器](https://github.com/mingxidea/a2-a3-experiments/blob/cf686308fca429bbd9e042c56f3af7f981dcfe65/results/A3/rd-k32768/score.py) · [原始像素读取](https://github.com/mingxidea/a2-a3-experiments/blob/cf686308fca429bbd9e042c56f3af7f981dcfe65/experiments/codec_demo/fr_supplement.py) · [本轮复算入口](fill_official_topiq.py)

从包含本轮 A4 脚本的仓库根目录运行。`PINNED_REPO` 指向含原技术评分表、旧四档 PNG 和评分器源码的 `cf68630` 完整检出。`--new-assets` 指向发布包解压根目录，内含 `results/render/out` 和 `results/reference`。已有官方模型权重从本机加载，`--cache` 可用于中断后续算。[发布说明](https://github.com/mingxidea/a2-a3-experiments/blob/cf686308fca429bbd9e042c56f3af7f981dcfe65/kodak24-lowrate/README.md)

```sh
python results/A4/phase0-audit/fill_official_topiq.py \
  --repo "$PINNED_REPO" \
  --inventory "$PINNED_REPO/kodak24-lowrate/results/八档逐图评分.csv" \
  --new-assets "$RELEASE_ROOT" \
  --weights "$WEIGHTS/cfanet_nr_koniq_res50-9a73138b.pth" \
  --cache "$RUN_CACHE" --output "$OUTPUT_DIR"
```

同一检出和发行包可用于重算 DINOv2。八档清单的同级目录 `evaluation/dinov2` 中存有归档 CLS 分与新四档回执。程序按原图来源缓存，每次续算仍复核全部输入 PNG 摘要。以下命令使用 CPU、FP32、4 线程和批量 8。

```sh
python results/A4/phase0-audit/fill_dinov2_spatial.py \
  --repo "$PINNED_REPO" \
  --inventory "$PINNED_REPO/kodak24-lowrate/results/八档逐图评分.csv" \
  --new-assets "$RELEASE_ROOT" --teacher "$WEIGHTS/dinov2-base" \
  --cache "$RUN_CACHE/dinov2" --output "$OUTPUT_DIR" --threads 4 --batch-size 8
```

CSD 使用原历史进程的 `--worker csd` 入口，按档位运行独立 CPU 子进程。程序复核代码、权重、原型和输入 PNG 的摘要，用旧四档 40 张冷启动样本检查重现误差，再复算八档。已有原型单文件时可传 `--centers`，程序仍按同一 SHA 核验。[本轮执行入口](fill_csd.py)

```sh
python results/A4/phase0-audit/fill_csd.py \
  --repo "$PINNED_REPO" \
  --inventory "$PINNED_REPO/kodak24-lowrate/results/八档逐图评分.csv" \
  --new-assets "$RELEASE_ROOT" --weight "$WEIGHTS/csd-vit-l/pytorch_model.bin" \
  --prototype-archive "$HISTORICAL_RELEASE/a2a3-008.zip" \
  --cache "$RUN_CACHE/csd" --output "$OUTPUT_DIR"
```
