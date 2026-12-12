# RDEIC Kodak 原生码流

使用作者公开实现提交 `341ba4bf1e3886123de771fdd6ffd7d5ed8b3301`，加载 Stable Diffusion 2.1 Base 和作者的 `rdeic_0.1_step2.ckpt`，固定空提示词、DDPM 两步、guidance 1.0、每图 seed 231。分片权重覆盖原始模型全部学习参数，压缩熵表通过官方 `update(force=True)` 重建。PSNR 与 SSIM 沿用原尺寸 RGB 的冻结 Stage 0 实现。[官方项目](https://github.com/huai-chang/RDEIC/tree/341ba4bf1e3886123de771fdd6ffd7d5ed8b3301) · [作者分片推理入口](https://github.com/huai-chang/RDEIC/blob/341ba4bf1e3886123de771fdd6ffd7d5ed8b3301/inference_partition.py) · [论文](https://arxiv.org/abs/2410.02640)

每图按作者的 `write_body` 写原生 `.bin`，包括形状、两段长度、CompressAI rANS 主潜变量码流和 torchac 0.9.3 超潜变量码流。整文件字节均进入 bpp。独立解码进程读取码流及共享模型恢复 PNG。Kodak 原尺寸均为 64 的整数倍，解码宽高按码流中的超潜变量尺寸乘 64 得到。模型权重与 PNG 独立于码流计费。Windows 使用 MSVC 编译原版 torchac C++，使用本地已编译 CompressAI 1.2.8 扩展。工作区包含中文目录，编译暂存在 ASCII 路径，生成的扩展回填实验依赖目录。Lightning 兼容代码仅连接改名的训练符号。旧 checkpoint 的三类训练元数据通过 weights-only 允许清单读取。关闭可选 xformers。24 图使用统一的 CPU 熵解码和 CUDA FP32 生成后端。仅扩散、控制和 VAE 模块上卡，普通注意力按 512 个 query 分块执行原公式，禁用 TF32。

从工作区根目录运行：

```powershell
$codec = "work/weekly-1210-codecs/rdeic/codec.py"
python -B $codec preflight
python -B $codec encode --limit 24 --threads 6
python -B work/weekly-1210-codecs/rdeic/decode_cuda.py decode --limit 24
python -B work/weekly-1210-codecs/rdeic/metrics.py --count 24
```


## 独立读盘复核

同一 1361 B 的 kodim01 文件以 CPU 和 CPU/CUDA 两种后端独立解码。两次使用 seed 231，各设备的随机数生成器独立，恢复像素存在差异。

| 后端 | bpp | PSNR（dB） | RGB SSIM | 解码秒数 |
| --- | ---: | ---: | ---: | ---: |
| CPU | 0.02768962 | 20.47793 | 0.421256 | 83.11 |
| CPU 熵解码 + CUDA FP32 | 0.02768962 | 20.45646 | 0.420980 | 10.62 |

CPU 验证单图独立留档。所有模型参数、设备、源码 wrapper、权重和熵编码扩展的绑定见阶段收据。

## 半分辨率补充档

`0.1-step2-half-bicubic` 保持原生档的权重、DDPM 两步、空提示词与 seed 231，以 Pillow BICUBIC 将源图缩到原宽高一半，编码到作者原生负载，独立解码后以同一滤波器恢复原宽高。附加 9 B 大端头记录格式、档位和源宽高，尺寸按独立读盘时的卷标及原生负载解码尺寸复核，9 B 全计入以原图像素数为分母的码率。相同 codec 权重，空间分辨率是新增的操作点。最大原生包的 kodim05 单独预检，保留在 `half/smoke/`，正式半分辨率面板保存于 `half/`。

```powershell
$half = "work/weekly-1210-codecs/rdeic/half.py"
python -B $half encode --source kodim05
python -B $half decode --source kodim05
python -B $half encode
python -B $half decode
python -B work/weekly-1210-codecs/rdeic/combined.py
```

## Kodak24 两档实测

| 档位 | 图像数 | 每图均值 B | 实测 bpp | PSNR（dB） | SSIM | 编码 / 解码（秒/图） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1-step2 | 24 | 1202.33 | 0.02446153 | 22.3523 | 0.55590 | 14.62 / 2.65 |
| 0.1-step2-half-bicubic | 24 | 363.00 | 0.00738525 | 20.7048 | 0.51577 | 2.01 / 0.79 |

合并表共48行，按源对应24张原图。原生档头部为20 B，半分辨率档为29 B，均逐文件解析两个熵段核验。合并表的 `payload_bytes` 记录两段纯熵字节总和，`header_bytes` 记录全部头部，`outer_header_bytes` 记录半分辨率外层9 B。所有码流与恢复 PNG 的 SHA-256 均由文件重算。
