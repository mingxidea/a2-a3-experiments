# A2 与 A3 生成式图像传输实验

[A5 八档评价与极低码率对照](results/A5/README.md) · [A3 在极低码率下的真实接收图](results/A5/a3-lowrate-images/README.md)

本仓库记录基于 **VAA（Vision as Adaptations）** 思路构建的 **A2** 与 **A3** 生成式图像传输实验：
- **A2**：采用「内容向量 + 预装风格向量」双路低秩适配驱动 `Qwen-Image`。
- **A3**：在**单图单风格**口径下，系统评估后训练量化（PTQ）、内容降维与 VAA Stage 2 率失真训练（RD）。在固定 3 源图 × 4 风格上，`K=32768` 七档 RD 的实测码率覆盖 **`0.0200–0.2139 bpp`**，并已进一步扩展至全量 **Kodak24 × 新十类风格**。

**核心入口**：
- **风格偏好模型**：[NR R01 训练与选模](results-r01/实验报告.md) · [FR R02 内容保留与 Kodak24 复验](results-fr-r02/实验报告.md) · [Kodak24 逐图评分](results-fr-r02/Kodak24-FR.csv) · [模型权重](https://github.com/mingxidea/a2-a3-experiments/releases/tag/style-topiq-r02)
- **A2 双向量基线**：[A2 实现原理总结](A2实现原理总结.md) · [A2 全量报告](results/A2/report.md)
- **A3 早期三阶段实验**：[A3 完整报告](results/A3/report.md) · [码率-画质曲线](results/A3/rate-quality-003-030.png) · [低码率视觉对照](results/A3/kodim23-kodim13-near005.jpg)
- **A3 明细与溯源**：[Phase 0 逐点结果](results/A3/a3-points.csv) · [Phase 1 降维扫描](results/A3/phase1_dim_scan_summary.csv) · [Phase 2 RD 曲线](results/A3/phase2_rd_curve.csv) · [实验溯源](results/A3/provenance.md) · [校验记录](results/A3/verification.log)

---

## 1. Kodak24 八档实测与联合偏好评分

在同样的 24 张源图和 10 种风格上，新加入 0.015、0.035、0.080、0.220 bpp，共得到八档 1,920 张图。0.015 档实测每张 735–737 字节，比 0.020 档少 25.03%，首次使用目标风格时节省 4.52%。[八档实验报告](kodak24-lowrate/results/八档实验报告.md) · [逐图评分](kodak24-lowrate/results/八档逐图评分.csv) · [同图八档对照](kodak24-lowrate/results/kodim03-vector.png) · [图像、码流与接收端记录](https://github.com/mingxidea/a2-a3-experiments/releases/tag/kodak24-a3r3-20261205)

代码、校验清单与历史训练包可从实验入口取得。配套课堂包含可本地打开的交互讲义、示例图、标签和训练脚本。[实验文件入口](kodak24-lowrate/README.md) · [TOPIQ 课堂](topiq-classroom/)

- **原始四档 A3R3 实测**：覆盖 `24 张 Kodak 原照 × 10 类风格 × 4 档码率`（共 960 图），逐图表同时汇报**风格已预装（`installed_bpp`）**与**首次使用（`first_use_bpp`）**两套真实码流口径。
- **同口径常规编码基线**：补齐 `600` 个空间重采样点与 `209` 个原生 `< 0.24 bpp` 工作点（VTM 4:4:4 / MBT2018 / Cheng2020 Anchor）。
- **联合偏好模型状态**：`Style-TOPIQ-FR v2` 在封存测试集上已通过参考错配识别门禁，但匹配联合排序与纯风格排序未达发布门槛，因此 Kodak24 主表按规程保留该列为空值。

> 相关入口：[24 源实测报告与图像](results/A3/kodak24-new10/README.md) · [四档按源汇总](results/A3/kodak24-new10/a3_kodak24_summary_by_point.csv) · [Kodak24 常规编码基线](results/A2-codec-demo/baselines-resampled-kodak24/report.md) · [联合偏好模型封存报告](results/A3/joint-topiq-fr/joint_fr_training_report.md)

---

## 2. A3 新十类风格管线与 `Style-TOPIQ`

在固定三源图上锁定新十类风格、验证 `A3R3` 帧头压缩收益，并完成首版 `Style-TOPIQ-NR` 与 `Style-TOPIQ-FR` 的训练及封存测试。

> 相关入口：[新十类实验报告、图像与评分](results/A3/new10-pipeline/README.md) · [十类偏好模型训练与封存测试](results/A3/new10-pipeline/topiq_training_report.md) · [R020 帧头消融数据](results/A3/new10-pipeline/header_ablation_r020.csv)

---

## 3. A3 七档极低码率实验（`K=32768`）

完成 21 个内容包拟合与 84 张风格图渲染：84 条预装风格码流全部 `< 0.24 bpp`，且均通过接收端逐元素零误差 rANS 解码核验；连同历史对照与传统编解码基线共评测 **187 张**图像。

> 相关入口：[中文实验报告](results/A3/rd-k32768/实验结果.md) · [七档实测汇总](results/A3/rd-k32768/summary_by_point.csv) · [码率-画质曲线](results/A3/rd-k32768/rate_quality_under_024.png) · [四风格实图对照](results/A3/rd-k32768/kodim03_style_comparison.jpg) · [全部渲染图](results/A3/rd-k32768/render/out) · [实际码流](results/A3/rd-k32768/render/streams) · [187 张逐图评分](results/A3/rd-k32768/points_all_metrics.csv) · [PTQ 码率配对](results/A3/rd-k32768/ptq_rate_matched_pairs.csv) · [核验记录](results/A3/rd-k32768/verification.log)

> 注：本轮新增产物可直接随当前分支获取；此前发布的 A2/A3 历史大体积资产请通过下方 Release 分卷还原。

---

## 4. 空间重采样基线（三源先导实验）

在固定三张 Kodak 原照上，每张运行 25 个真实编码工作点。`VTM 4:4:4`、`MBT2018` 与 `Cheng2020 Anchor` 均采用双三次降采样/升采样，75 个重采样点中有 64 个低于 `0.10 bpp`。

> 相关入口：[结果报告](results/A2-codec-demo/baselines-resampled/report.md) · [75 点实测指标](results/A2-codec-demo/baselines-resampled/measurements_resampled.csv) · [与 A3 对比曲线](results/A2-codec-demo/baselines-resampled/rate_quality_resampled_vs_a3.png) · [VTM 图像对照](results/A2-codec-demo/baselines-resampled/vtm_native_vs_half.jpg)

---

## 5. 风格建模正式数据集与视觉模型评分

`OmniConsistency` 固定版本共包含 **2,605** 对图像，每张风格图对应 **22** 个模拟画像偏好分。正式 FR/NR 划分按源互斥切分为：
- 训练集：`1,529`
- 开发集：`429`
- 封存测试集：`333`
- 历史选类验证集（不参与正式训练/评测）：`314`

配套还原脚本支持按划分拉取原始图像并逐一校验 `SHA-256`。

> 相关入口：[数据集、划分与逐图还原说明](results/style-modeling-data/dataset/README.md) · [57,310 条逐图偏好评分](results/style-modeling-data/dataset/omni/ratings.csv) · [成图训练标签与跨模型评审](results/style-modeling-data/ratings/README.md)

---

## 6. 历史资产下载与还原

[完整实验分卷（a2-a3-20261202）](https://github.com/mingxidea/a2-a3-experiments/releases/tag/a2-a3-20261202)归档了历史实验输入、适配向量、真实码包、解码图、原始评分、运行日志与报告；主分支仅保留便于审阅的代码与核心统计结果。完整文件清单与校验和见 [FILES.csv](FILES.csv)，分卷大小与 `SHA-256` 见 [assets.json](assets.json)。

将全部 Release 附件下载至同一目录后，在主分支根目录下使用 **Python 3.11+** 运行：

```sh
python restore.py ./downloaded-assets ./restored
```

---

## 7. 复现环境说明

- **路径适配**：历史命令中记录了原 Windows 工作区与 Linux 云机路径，跨机复现时请按本地目录结构调整。
- **硬件与模型**：生成阶段依赖冻结的 `Qwen-Image` 权重、归档的 `UniLoRA` 投影规则与 **48 GiB GPU**；基础模型、第三方评分器权重与 Python 依赖需按原模型版本单独配置。
- **关键入口与溯源**：
  - A3 降维拟合的 `runtime.json` 完整记录了共享模型标识、权重哈希、库版本及训练超参；
  - 统一评分入口见 `results/A3/strong-nine/score.py`；
  - 原版 A2 接收端参考实现见 `results/A2/receiver.py`；
  - 复现所需的 24 份 A2 内容包与 22 份风格包均已在 Release 分卷中按接收端路径提供。
