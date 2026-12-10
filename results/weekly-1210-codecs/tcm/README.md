# LIC-TCM Kodak24 实体码流

使用作者发布的 PyTorch 实现及其 N=64、M=320 的最低两档公开 MSE 权重。λ=0.0025 和 λ=0.0035 是训练的率失真权重。测试分别读取 24 张本地 Kodak 原图，保留原尺寸，编码为实际 rANS 数据，另起解码进程从磁盘读取码包。PSNR、SSIM、RGB MS-SSIM 均在解码后写盘的 8-bit RGB 图像上复算。[官方实现固定提交](https://github.com/jmliu206/LIC_TCM/tree/6c6d7a364817a4c372bd210dbbcb175f9172caa0) · [论文](https://openaccess.thecvf.com/content/CVPR2023/html/Liu_Learned_Image_Compression_With_Mixed_Transformer-CNN_Architectures_CVPR_2023_paper.html)

## 文件与码率

作者的 `compress` 输出两个熵串。此复跑写入 `TCM1` 容器，含原图尺寸、潜变量尺寸、模型档、权重 SHA-256 和两个熵串的大小。63 字节容器头随实际熵串一起计入文件。实际 bpp 为文件字节数乘 8 除以原图像素数。另保留仅熵串的 bpp 以解释与作者评测输出的口径差异。解码器使用公开权重及文件本身复原图像。位置外的模型权重属于预安装解码模型。

固定缩放采用 λ=0.0025 与 Pillow RGB BICUBIC。将原生低档中实测码率最高的 kodim13 用作尺寸预试。1/4、1/5、1/6 的实际码率分别为 0.023499、0.016581、0.012919 bpp，因此选择 1/5 检验 R020、1/6 检验 R015。缩放和预算只使用实体字节作判断。该图包含在随后的全体 24 图测试中。

Kodak 原图均有 393,216 像素，0.015 和 0.020 bpp 的文件上限分别为 737 和 983 字节。1/6 缩放后最高码率来自 kodim05，达到 983 字节。在全体图像上以同一缩放比检验预算，避免按图选择缩放比。另以同一权重独立测试 1/8 作为 R015 的第二次全图核验。

| 权重与固定缩放 | 文件上限 737 B | 文件上限 983 B | 最大文件 |
|---|---:|---:|---:|
| λ=0.0025，原生 | 0/24 | 0/24 | 20,787 B |
| λ=0.0035，原生 | 0/24 | 0/24 | 26,567 B |
| λ=0.0025，1/5 | 18/24 | 22/24 | 1,267 B |
| λ=0.0025，1/6 | 22/24 | 24/24 | 983 B |
| λ=0.0025，1/8 | 24/24 | 24/24 | 683 B |

| 权重与固定缩放 | 平均实际 bpp | 平均 PSNR (dB) | 平均 SSIM | 平均 RGB MS-SSIM |
|---|---:|---:|---:|---:|
| λ=0.0025，原生 | 0.16304 | 30.035 | 0.80909 | 0.94317 |
| λ=0.0035，原生 | 0.20577 | 30.848 | 0.83316 | 0.95322 |
| λ=0.0025，1/5 | 0.01370 | 22.783 | 0.56558 | 0.74743 |
| λ=0.0025，1/6 | 0.01126 | 22.293 | 0.55256 | 0.72010 |
| λ=0.0025，1/8 | 0.00871 | 21.559 | 0.53651 | 0.67651 |

缩放容器 `TCM2` 额外保存内部宽高，头部共 71 字节。内部宽高为原尺寸乘固定缩放比例后 round。冻结 SWAtten 在 128 像素补边时触发无法划分注意力窗的边界分支。缩放输入采用 128 倍数、最低 256 像素的对称零填充，保留冻结变换。解码从文件取内部尺寸，裁去填充，将内部重建量化为 RGB8，再以 Pillow BICUBIC 恢复原尺寸并计算指标。所有填充造成的熵串开销计入实际 bpp。

λ=0.0025 权重 543,791,816 字节，SHA-256 `9a3602a7fe9c904a11d206891cbd3a49be139293b015f91c1d7a064506f63f0d`。[作者权重](https://drive.google.com/file/d/1zpkW_MCkUWl8nRUlza0L7Fk7dXlXciZd/view)

λ=0.0035 权重 543,791,816 字节，SHA-256 `2bdb3abf37ae9c656d8e5cb4704f3c604221b748437272b63a98a2a9a8ce220d`。[作者权重](https://drive.google.com/file/d/1x2rfIQAv8RsjM3zEByDdOZJtEcPU5XZT/view)

## 复跑

将固定提交源码归档展开至 `work/weekly-1210-codecs/tcm/LIC_TCM-6c6d7a364817a4c372bd210dbbcb175f9172caa0`，两份权重放在其上级目录并命名为 `0.0025.pth.tar` 和 `0.0035.pth.tar`。本次用项目现有 Python、备份中的 CompressAI 1.2.8 原生 rANS 扩展及本地 timm。CPU 三线程执行。

```powershell
$py = (Get-Content runtime.json | ConvertFrom-Json).python
$backup = 'M:/风格建模备份-20261119-1639/work/a2-codec-deps'
$env:PYTHONPATH = "$backup/compressai-1.2.8;$backup/python-packages;work/topiq/vendor"
$entry = 'results/weekly-1210-codecs/tcm/benchmark.py'
foreach ($rate in @('0.0025', '0.0035')) {
    & $py -B $entry encode --rate $rate
    & $py -B $entry decode --rate $rate
}
foreach ($scale in @('1/6', '1/5')) {
    & $py -B $entry encode --rate 0.0025 --scale $scale
    & $py -B $entry decode --rate 0.0025 --scale $scale
}
foreach ($stage in @('encode', 'decode', 'metrics')) {
    & $py -B $entry $stage --rate 0.0025 --scale 1/8 --out results/weekly-1210-codecs/tcm/r015-extra --threads 1
}
& $py -B $entry metrics --extra-out results/weekly-1210-codecs/tcm/r015-extra
& $py -B results/weekly-1210-codecs/score_panel.py results/weekly-1210-codecs/tcm/per-image.csv --metrics dino fr ms_ssim lpips
```

五档共 120 条记录，参考图 SHA-256 与 A7 Kodak24 逐源一致。统一评价复算 PSNR、SSIM、DINO、LPIPS-Alex 及项目的 pyiqa MS-SSIM。统一表的 `ms_ssim` 使用 pyiqa 定义，码流原始表的 `ms_ssim` 使用 RGB 定义。运行凭据分别绑定实际码流清单和统一评分表。

[逐图实际码率、指标及三方文件哈希](per-image.csv) · [汇总](summary.csv) · [运行凭据](receipt.json) · [统一评分](unified-scores.csv) · [统一评分凭据](unified-receipt.json) · [实测入口](benchmark.py) · [1/8 独立测试](r015-extra/0.0025_s1-8/summary.csv)
