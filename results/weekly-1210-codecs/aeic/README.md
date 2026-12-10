# AEIC-SE 单步生成式压缩对照

五个已发布权重各有 24 张 Kodak 原图、完整码流和解码 PNG。本次逐文件复核了 120 组原图、码流及解码图的 SHA-256，重新计算了完整 bpp 和原尺寸 RGB PSNR。每个码流自带 12 字节的原图尺寸与载荷长度，接收端预装模型。编码器来源固定在提交 `7222c2c85e8db7ea0b829a139313ab7f4fdea88c`。[AEIC 上游](https://github.com/LuizScarlet/AEIC) · [逐图记录](per-image.csv) · [归档与权重指纹](archive-receipt.json)

| 权重 | 张数 | 平均实际 bpp | 最大实际 bpp |
|---|---:|---:|---:|
| ft32 | 24 | 0.004608 | 0.006022 |
| ft16 | 24 | 0.008458 | 0.011678 |
| ft8 | 24 | 0.014934 | 0.021830 |
| ft4 | 24 | 0.024702 | 0.036601 |
| ft2 | 24 | 0.037644 | 0.053731 |

ft8 的平均值最接近 0.015，但其最大包超出 0.020。在所有源都须满足 0.015 或 0.020 的条件下，两个预算都只能从 ft32 和 ft16 中选择。

为复核生成式解码的可重复性，本次以 ft8 重新编码全部 24 张，并由单独进程从新生成的文件解码。锁定原 CLI、模型源码、权重、数值精度、种子及分块设置后，24 个码流和 24 张解码 PNG 都与归档逐字节一致。迁移版 CLI 的一次诊断得到完全相同的码流，但 24 张 PNG 都与锁定版不同，RGB 平均绝对差为 25.17（0–255）。仅凭此次对照无法将差异归因于某个组件。研究结果采用锁定版输出。[复跑收据](replay-receipt.json)

在项目根目录运行以下命令。第一个路径指含 `results/kodak24` 的既有实验归档，第二个路径指含 `work/repos/AEIC`、原 Python 环境和 `outputs/aeic-repro` 的原实验工作区。

```powershell
python -B results/weekly-1210-codecs/aeic/audit.py <archive>
python -B results/weekly-1210-codecs/aeic/replay.py <archive> <original-workspace> --rate 8
```

逐图表中 `archive_*` 为归档软件产生的评分。跨家族分析读取本次用同一套冻结评价器计算的结果。[统一评价脚本](../score_panel.py)
