# MS-ILLM Kodak24 实码流基线

使用 Meta NeuralCompression 的 MS-ILLM 公开权重与官方 `HiFiCAutoencoder.compress()`、`decompress()`。源码固定在 `3f122808255a2278eea049119367eb3abc434862`。`vlo1`、`vlo2`、`q1` 分别对应官方文件名里的目标 0.00218、0.00438、0.035 bpp。目标值用于标识权重，实测 bpp 由每张图实际写盘长度乘 8 再除以原尺寸像素数求得。[官方项目](https://github.com/facebookresearch/NeuralCompression/tree/3f122808255a2278eea049119367eb3abc434862/projects/illm) · [权重注册](https://github.com/facebookresearch/NeuralCompression/blob/3f122808255a2278eea049119367eb3abc434862/neuralcompression/zoo/_msillm.py) · [编码与解码实现](https://github.com/facebookresearch/NeuralCompression/blob/3f122808255a2278eea049119367eb3abc434862/neuralcompression/models/_hific_autoencoder.py)

每个 `.msi` 文件内含官方 CompressAI rANS 的主潜变量与超潜变量字节串，以及本项目的 25 B 封装。封装记录格式标记、模型档位、原始及填充尺寸、两段长度与 CRC32，全部计入实测码率。预共享模型权重和导出的 PNG 不占码流字节。编码和解码分别由独立 CPU 进程执行。解码进程从磁盘读取码流及相应官方权重，恢复原尺寸 PNG。逐图表复核源图、码流及 PNG 的 SHA-256，验证尺寸、封装长度和实测 bpp，使用冻结 Stage 0 的原尺寸 RGB PSNR 与 Gaussian SSIM。各档权重、rANS 扩展、逐图记录及 wrapper 的 SHA-256 见各臂的运行收据。

在工作区根目录运行以下命令。官方源码、权重及 Python 依赖置于 `work/weekly-1210-codecs/msillm/`。Windows 运行复用备份中的 CompressAI 1.2.8 及已编译的 rANS 扩展，使用本机的 PyTorch 和先导指标准备的 NumPy/SciPy。每个阶段使用 4 个 CPU 线程。

```powershell
$codec = "work/weekly-1210-codecs/msillm/codec.py"
foreach ($level in @("vlo1", "vlo2", "q1")) {
    python -B $codec encode $level --threads 4
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    python -B $codec decode $level --threads 4
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
python -B work/weekly-1210-codecs/msillm/metrics.py vlo1 vlo2 q1
```

- `per-image.csv` 包含完整字节数、分段字节数、码率、逐图 SHA-256、PSNR、SSIM 与各阶段耗时。码流、源图及重建图路径相对于工作区根目录。
- `summary.csv` 按档报告每图字节数、bpp、PSNR、SSIM 与各阶段耗时的算术均值。
- 各档目录保存独立运行收据、阶段表、`streams/` 文件及由这些文件读盘解码产生的 `images/`。

## Kodak24 实测结果

| 档位 | 权重目标 bpp | 图像数 | 均值 B | 实测 bpp | PSNR（dB） | SSIM | CPU 编码 / 解码（秒/图） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vlo1 | 0.00218 | 24 | 216.50 | 0.00440470 | 20.5405 | 0.49148 | 1.38 / 6.46 |
| vlo2 | 0.00438 | 24 | 372.00 | 0.00756836 | 21.6803 | 0.50443 | 2.25 / 6.63 |
| q1 | 0.035 | 24 | 2090.67 | 0.04253472 | 24.7310 | 0.61616 | 1.95 / 6.18 |

三档共核验 72 个码流、72 张独立恢复图及 24 张原始源图的 SHA-256。对封装另验证了往返解析、错档、截断和负载损坏。
