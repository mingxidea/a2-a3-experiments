# 空间重采样基线的输入与复算

本次实测使用 Kodak 的 kodim03、kodim13 和 kodim23。每张原照对应 11 个 VTM 点、7 个 MBT2018 点、7 个 Cheng2020 Anchor 点。降采样与解码后的升采样均使用 Pillow BICUBIC，编码尺寸的宽和高均为 64 的整数倍。每个点的码率分母均为原照的 393,216 像素。

## 码流

- `vtm_resampled.py` 使用原 Track A 的 VTM 24.0、ffmpeg、配置及颜色转换参数。脚本核对四个工具或配置的 SHA-256。每个文件开头以小端序的两个 uint16 保存原宽高，随后是实际 VTM Annex B 码流。CSV 中的 `bitstream_bytes` 包含这 4 字节。原生 VTM 对照沿用历史 Track A 的实际 Annex B 文件大小。
- `learned_resample.py` 使用 CompressAI 1.2.8、官方 MSE 权重和 CPU rANS。编码与解码在独立 Python 进程中执行。26 字节的大端 CAS1 头含版本标记、模型和质量档、原图和编码宽高、latent 高宽，以及两个熵编码串的长度。接收端从真实文件解析这两个串并调用模型的 `decompress`。每张 PNG 均从解码结果升采样得到。运行记录见 `learned-codec.log`，六个权重的散列记录在 `learned.json`。

## 评分与报告

重采样逐点清单为 `score_inventory.json`，原生清单为 `native_inventory.json`。沿用 A3 的 `results/A3/rd-k32768/score.py` 对最终 RGB 图评分。四个无参考模型各用独立工作进程，权重散列、清单散列、命中缓存数和实际推理数见 `scores/*.receipt.json` 及 `native-scoring/scores/*.receipt.json`。普通图像重建没有目标风格。A3 曲线采用上次已发布的 K=32768、三源四风格七档结果。

在原项目目录结构下运行 `python results/A2-codec-demo/baselines-resampled/report.py` 可复核输入文件并重新生成比较表和曲线，再运行同目录的 `compare_vtm_images.py` 可生成逐源图像对照。若从 GitHub 下载项目，原始 Kodak 图、原生 Track A 码流和还原图、VTM 运行协议都已收录于仓库原有的 A2/A3 分卷，其位置和散列见仓库根目录的 FILES.csv。按仓库 README 的还原说明备齐这些历史资产后，即可在同一目录结构下复算。复跑编码另需对应的二进制程序、官方模型权重及 Python 环境。
