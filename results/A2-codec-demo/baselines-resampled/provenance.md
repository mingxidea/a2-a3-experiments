# 空间重采样基线：输入溯源与复算说明

本实验基于 Kodak 的 `kodim03`、`kodim13`、`kodim23` 三张原照，每源包含 **11 个 VTM 点**、**7 个 MBT2018 点**与 **7 个 Cheng2020 Anchor 点**。编解码前后的空间缩放统一采用 Pillow `BICUBIC` 插值，编码尺寸宽高均对齐至 `64` 的整数倍；所有码率分母固定为原图 `393,216` 像素。

---

## 1. 真实码流封装规范

- **VTM 4:4:4（`vtm_resampled.py`）**：沿用 Track A 的 `VTM 24.0`、`ffmpeg`、配置文件及色彩空间转换参数，脚本自动校验四项工具/配置的 `SHA-256`。每个码流文件以 `4 B`（两个小端 `uint16` 记录原图宽高）为前缀，后接真实 VTM Annex B 码流；CSV 中的 `bitstream_bytes` 包含这 `4 B`。原生 VTM 对照直接采用 Track A 历史 Annex B 文件大小。
- **CompressAI 神经编解码（`learned_resample.py`）**：使用 `CompressAI 1.2.8`、官方 MSE 权重与 CPU rANS，编码与解码在独立 Python 进程中完成。码流带 `26 B` 大端 `CAS1` 帧头（版本标记、模型与质量档、原图/编码/潜变量宽高，以及两路熵码长度）；接收端从真实码流解包并调用 `decompress` 重建，再升采样输出 PNG。运行日志见 `learned-codec.log`，6 个模型权重哈希记录在 `learned.json`。

---

## 2. 评分与复算入口

- **评分协议**：重采样与原生清单分别为 `score_inventory.json` 与 `native_inventory.json`，统一复用 `results/A3/rd-k32768/score.py` 对最终 RGB PNG 打分。四个无参考模型在各自独立进程中运行，权重哈希、清单哈希、缓存命中数与新推理数均记录于 `scores/*.receipt.json` 及 `native-scoring/scores/*.receipt.json`。普通重建基线不含目标风格；A3 对照曲线取自已发布的 `K=32768` 三源四风格七档结果。
- **本地复算**：
  1. 在原项目目录结构下运行 `python results/A2-codec-demo/baselines-resampled/report.py` 校验输入并重生成汇总表与曲线；
  2. 运行同目录 `compare_vtm_images.py` 生成逐源视觉对照图。
- **历史资产准备**：若从 GitHub 克隆仓库，原始 Kodak 图像、原生 Track A 码流/解码图及 VTM 协议均归档在 Release 分卷中（路径与哈希见根目录 `FILES.csv`）。按根 `README.md` 还原历史资产即可复算汇总；如需从头重跑编码，须另行配置对应二进制程序、官方权重与 Python 环境。
