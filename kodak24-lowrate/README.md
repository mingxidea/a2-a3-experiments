# Kodak24 八档风格化传输实验

本轮在 Kodak24 的 24 张源图和十种固定目标风格上新增 0.015、0.035、0.080、0.220 bpp 四档，结合原有四档分析 1,920 个真实输出。预装目标风格时，最低档每张实传 735–737 字节。八档都使用冻结的 NR R01、FR R02 评分。独立真人偏好仍需同源、同风格候选盲选验证。[中文报告](results/八档实验报告.md) · [八档逐图评分](results/八档逐图评分.csv) · [八档均值](results/evaluation/rate-gains/rate_points.csv) · [评分曲线](results/evaluation/rate-curves.png)

## 文件与下载

| 内容 | 入口 |
|---|---|
| 新增 960 张原尺寸图、24 张源图、两种传输码流、接收端回执、拟合记录和八档评估 | [完整实验包](https://github.com/mingxidea/a2-a3-experiments/releases/download/kodak24-a3r3-20261205/Kodak24-A3R3-lowrate.zip) |
| 960 份新增接收端原生 ZIP、4 份历史码流回放、接收端输入、运行日志与初次评分记录 | [补充运行包](https://github.com/mingxidea/a2-a3-experiments/releases/download/kodak24-a3r3-20261205/Kodak24-A3R3-lowrate-supplement.zip) |
| 第一张试跑源图的 0.015 与 0.020 对照 | [实图与逐风格评分](kodim03-pilot/) · [原始压缩包](https://github.com/mingxidea/a2-a3-experiments/releases/download/kodak24-a3r3-20261205/kodim03-pilot.tar.gz) |
| 统计和复核 | [相邻各档配对区间](results/evaluation/rate-gains/adjacent_intervals.csv) · [同源同风格排序](results/evaluation/rate-gains/same_style_order.csv) · [192 份码流的独立解码](results/evaluation/packet_audit.csv) · [四档回放校验](results/provenance/replay-controls.json) |
| 训练输入与权重 | [原始训练包](https://github.com/mingxidea/a2-a3-experiments/releases/download/kodak24-a3r3-20261205/style-topiq-r01-training.zip) · [R01 各候选权重](https://github.com/mingxidea/a2-a3-experiments/releases/tag/style-topiq-r02) · [FR R02 内容头](../results-fr-r02/fit/a05.pt) |
| 原有四档图像和数据 | [Kodak24 历史实验](../results/A3/kodak24-new10/README.md) |
| 本次 Release 的文件摘要 | [SHA-256 清单](SHA256SUMS.txt) |

将完整实验包和补充运行包解压到同一目录，可按相对路径配对输出、回执、原生接收端 ZIP 及拟合参数。单个原生 ZIP 含 `generation.json`、`content.vup` 和 `style.vup`，传输 bpp 按报告中的已装或首次使用码流计算。补充包内的 `MANIFEST.sha256` 可逐文件校验，`scoring-inputs/weight-inventory.json` 记录共享评分模型的文件大小和摘要。

## 复现

生成使用固定提交 `8996816a23c95a3c0af8db90f122f9b0b1f2364d` 对应的接收端。R01、R02 的发布提交为 `f7bb7bf9b8afc6ed1e8f0c3c88f6e761b1a19c52`。服务器目录、模型与生成设置见实验配置，运行脚本中的工作目录可按部署位置调整。[实验配置](results/provenance/run-protocol.json) · [GPU 生成入口](launch_gpu.sh) · [冻结模型评分说明](SCORING.md) · [DINOv2 与配对分析](DINOV2.md)
