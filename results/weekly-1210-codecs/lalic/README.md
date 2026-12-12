# LALIC（RWKV）Kodak24 实码流对照

采用作者公开的 MSE 权重，对 Kodak24 24 张原图运行 LALIC 的实际 rANS 编解码。原生档与固定 BICUBIC 外部缩放档分别报告。评价使用原图尺寸，包内记录原图及内部尺寸。

| 设置 | 原图数 | 完整包 bpp 均值 | bpp 范围 | RGB8 PSNR 均值 | ≤0.015 | ≤0.020 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [q1-bicubic-112](per-image-q1-bicubic-112.csv) | 24 | 0.008989 | [0.006083, 0.014872] | 21.682 dB | 24/24 | 24/24 |
| [q1-bicubic-128](per-image-q1-bicubic-128.csv) | 24 | 0.009661 | [0.006327, 0.016663] | 22.015 dB | 22/24 | 24/24 |
| [q1-bicubic-160](per-image-q1-bicubic-160.csv) | 24 | 0.012455 | [0.007548, 0.023417] | 22.622 dB | 20/24 | 22/24 |
| [q1-bicubic-192](per-image-q1-bicubic-192.csv) | 24 | 0.014682 | [0.008443, 0.028870] | 23.148 dB | 16/24 | 22/24 |
| [q2-native](per-image-q2-native.csv) | 24 | 0.188195 | [0.077291, 0.510559] | 30.846 dB | 0/24 | 0/24 |
| [q1-native](per-image.csv) | 24 | 0.116943 | [0.046773, 0.301249] | 29.251 dB | 0/24 | 0/24 |

作者原生 q1 公布的 Kodak 平均点为 0.114841 bpp / 29.255744 dB。其评测按熵流有效载荷计数。本地 q1 原生对应有效载荷 0.114848 bpp，浮点输出 PSNR 29.256304 dB。本次本地结果包含 103 B 的传输封装，每图分母为原始 W×H。CPU 翻译与官方 CUDA 二进制的逐像素及跨后端流兼容性未测试。 [作者结果](https://github.com/sjtu-medialab/RwkvCompress/blob/d2808464be304a956ff94687b1b0f2c1e68fe8dc/results/kodak-lalic.json)

## 封装与复跑

作者源码固定到 d2808464，q1 权重来自仓库指向的 Drive，下载的文件名为 lalic-q1.pth。本机没有 nvcc，CPU C++ 实现跟随上游的 32 段 BiWKV4 前向递推。合成张量的独立稠密检验最大绝对差为 2.5×10⁻⁶。严格加载作者权重，其余变换、码本和码流调用沿用上游。CPU rANS 来自本地 CompressAI 1.2.8。

每个 LLC1 文件包含模型档位、原始尺寸和内部尺寸、潜变量几何、11 段流的长度与 rANS 数据。逐图从磁盘码流重建各组件并解码。外部缩放先 BICUBIC 缩到指定长边，再按原算法居中补零。解码裁掉补边后，在 RGB8 上 BICUBIC 恢复原始尺寸。表中路径相对项目根。编码和解码计时包含本地作业并发影响。

q2 原生使用作者公开的 q2 权重。本地 q2 的有效载荷为 0.186100 bpp，浮点输出 PSNR 为 30.853382 dB。作者公布 0.186171 bpp / 30.853991 dB。独立码流审计逐项核验六种设置的 144 个传输包与输入、输出图像的哈希。本地新进程从每种设置的首个持久化包解码，5 个设置与存档的 RGB8 输出逐分量一致，q1 原生首图有 17/1,179,648 个分量相差 1 个 RGB8 量化级。

## MRT 备选

MRT 官方仓库已有真实码流评测入口；执行要求训练好的 Stage-2 final.pt。仓库列出的 TiTok 和 MaskGIT 权重属于训练基座。GitHub Releases 为空，仓库树及说明未找到可下载的 MRT Stage-2 权重，本轮没有 MRT 实码流点。 [官方源码](https://github.com/luke1453lh/MRT) · [论文](https://arxiv.org/abs/2511.06717)

[预算汇总](summary.csv) · [码流审计](packet-audit.json) · [实际编码脚本](../../../work/weekly-1210-codecs/lalic/codec.py) · [CPU 算子](../../../work/weekly-1210-codecs/lalic/biwkv_cpu.cpp) · [官方源码及权重入口](https://github.com/sjtu-medialab/RwkvCompress)

## 统一保真与感知分数

[逐图冻结分数](unified-scores.csv)和[设置均值](unified-summary.csv)覆盖六种设置的完整 Kodak24。列包括原始 RGB PSNR、SSIM、Y MS-SSIM、AlexNet LPIPS 及 DINO 混合相似度，均对各自原图计算。[评分回执](unified-receipt.json)绑定全表及输入清单。DINO 的 120 张主批和 24 张 q2 扩批用相同模型权重与 CPU 评分协议，由图像和原图的 SHA-256 键拼接；逐图验证纳入了两批全部记录。
