# A2 与 A3 生成式图像传输实验

A2 以内容向量和预装风格向量驱动 Qwen-Image。A3 在单图单风格口径下比较直接量化、内容降维和率失真训练。在固定的 3 张源图与 4 种风格上，K=32768 的七档 RD 平均实测码率覆盖 0.0200–0.2139 bpp。

- [A2 实现说明](A2实现原理总结.md) · [A2 报告](results/A2/report.md)
- [A3 完整报告](results/A3/report.md) · [码率与画质图](results/A3/rate-quality-003-030.png) · [低码率图像对比](results/A3/kodim23-kodim13-near005.jpg)
- [Phase 0 逐点结果](results/A3/a3-points.csv) · [降维实验](results/A3/phase1_dim_scan_summary.csv) · [RD 曲线](results/A3/phase2_rd_curve.csv)
- [实验溯源](results/A3/provenance.md) · [校验记录](results/A3/verification.log)

## A3 七档极低码率实验（K=32768）

完成 21 个内容包拟合和 84 张风格渲染。84 条预装风格码流均低于 0.24 bpp，接收端逐元素核验通过。连同历史与传统编码基线，共评测 187 张图像。

- [中文实验报告](results/A3/rd-k32768/实验结果.md) · [七档实测汇总](results/A3/rd-k32768/summary_by_point.csv) · [码率与画质曲线](results/A3/rd-k32768/rate_quality_under_024.png)
- [四风格实图对照](results/A3/rd-k32768/kodim03_style_comparison.jpg) · [全部渲染图](results/A3/rd-k32768/render/out) · [实际码流](results/A3/rd-k32768/render/streams)
- [187 张逐图评分](results/A3/rd-k32768/points_all_metrics.csv) · [PTQ 配对](results/A3/rd-k32768/ptq_rate_matched_pairs.csv) · [核验记录](results/A3/rd-k32768/verification.log)

本轮新增产物随当前分支直接下载。下方分卷用于恢复此前发布的 A2/A3 实验。

## 空间重采样基线

固定三张 Kodak 原照，每张运行 25 个真实编码点。VTM 4:4:4、MBT2018 和 Cheng2020 Anchor 均采用双三次降采样和升采样，75 个重采样点中有 64 个低于 0.10 bpp。

[结果报告](results/A2-codec-demo/baselines-resampled/report.md) · [75 点指标](results/A2-codec-demo/baselines-resampled/measurements_resampled.csv) · [与 A3 的比较曲线](results/A2-codec-demo/baselines-resampled/rate_quality_resampled_vs_a3.png) · [VTM 图像对照](results/A2-codec-demo/baselines-resampled/vtm_native_vs_half.jpg)

## 风格建模正式数据与视觉模型评分

[数据集、训练划分与逐图还原](results/style-modeling-data/dataset/README.md) · [57,310 个逐图偏好评分](results/style-modeling-data/dataset/omni/ratings.csv) · [成图训练标签及跨模型评审](results/style-modeling-data/ratings/README.md)

OmniConsistency 固定版本含 2,605 对图像。每张风格图对应 22 个模拟画像分数。正式 FR/NR 划分含 1,529 个训练样本、429 个开发样本，另标出 314 个历史选类样本及 333 个封存测试样本。还原脚本可按划分下载原始图像并校验 SHA-256。

## A3 新十类风格与 Style-TOPIQ

[本轮实验报告、图像和评分](results/A3/new10-pipeline/README.md) · [十类偏好模型训练与封存测试](results/A3/new10-pipeline/topiq_training_report.md) · [R020 包头实验](results/A3/new10-pipeline/header_ablation_r020.csv)

## Kodak24 全量四档与联合偏好评分

A3R3 主表按 24 张原照、10 种风格和 4 个码率档组织。逐图表同时给出风格已预装和首次使用的实测 bpp。常规编码基线覆盖 600 个空间重采样点与 209 个原生点。Style-TOPIQ-FR v2 在封存测试中通过参考错配识别，匹配联合排序与纯风格排序低于发布门槛，Kodak24 表保留这列空值。

[24 源实测报告及图像](results/A3/kodak24-new10/README.md) · [四档按源汇总](results/A3/kodak24-new10/a3_kodak24_summary_by_point.csv) · [常规编码基线](results/A2-codec-demo/baselines-resampled-kodak24/report.md) · [联合偏好模型封存报告](results/A3/joint-topiq-fr/joint_fr_training_report.md)

## 下载与还原

[完整实验分卷](https://github.com/mingxidea/a2-a3-experiments/releases/tag/a2-a3-20261202)保存实验输入、适配向量、实际码包、解码图、原始评分、模型运行记录及报告。主分支提供便于浏览的代码和关键结果。完整相对路径和 SHA-256 见 [FILES.csv](FILES.csv)，分卷大小和 SHA-256 见 [assets.json](assets.json)。


下载全部发布附件到同一个目录，再从主分支运行以下命令。使用 Python 3.11 或更新版本，在新目录恢复实验文件。

```sh
python restore.py ./downloaded-assets ./restored
```

## 复现环境

历史命令记录了原 Windows 工作区和 Linux 云机路径。迁移时按本机位置调整。生成使用冻结的 Qwen-Image 权重、归档的 UniLoRA 投影和 48 GiB GPU。通用基础权重、第三方评分权重和 Python 环境按原模型版本另外配置。A3 降维拟合的 runtime.json 保存共享模型身份、权重文件哈希、库版本及训练参数。评分入口见 results/A3/strong-nine/score.py，原 A2 参考实现见 results/A2/receiver.py。复现用的 24 个 A2 内容包与 22 个风格包在完整分卷中按接收端路径提供。
