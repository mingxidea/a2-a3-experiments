# 恢复 A4 权重

从项目仓库根目录运行以下命令，下载本轮 Kodak24 验证实际使用的 NR、FR 风格基座及 FR 内容头。脚本检查压缩包和每一份权重的 SHA-256，然后将权重放到训练和推理记录所指的目录。

```sh
mkdir -p /tmp/a4-r03-weights
gh release download a4-style-topiq-r03 --repo mingxidea/a2-a3-experiments \
  --pattern 'a4-r03-frozen-models-01.zip' --dir /tmp/a4-r03-weights
python3 results/A4/release/restore_weights.py \
  --archive-dir /tmp/a4-r03-weights --manifest results/A4/release/frozen_weights.json
```

若要逐个复核所有候选权重，使用同一发布页下载对应条目，并将上面命令的 `--manifest` 切换为下表中的清单。清单给出每个归档的文件名、字节数、SHA-256 和成员路径。重复运行时，脚本会先验证已有文件。若该路径上已有不同内容，脚本会报告冲突。

| 权重范围 | 下载文件名模式 | 校验清单 |
| --- | --- | --- |
| 1.1、1.2 和优化步数对照 | `a4-phase1-1-2-weights-*.zip` | [phase12_weights.json](phase12_weights.json) |
| 1.3 风格消融的所有种子 | `a4-phase1-3-*.zip` | [phase13_weights.json](phase13_weights.json) |
| 1.4 各内容头与种子 | `a4-phase1-4-content-*.zip` | [phase14_weights.json](phase14_weights.json) |
| Kodak24 定型组合 | `a4-r03-frozen-models-01.zip` | [frozen_weights.json](frozen_weights.json) |

发布页也提供三份独立文件，便于只下载某一分支。清单的 `direct_assets` 记录它们对应的原始训练路径。[NR](https://github.com/mingxidea/a2-a3-experiments/releases/download/a4-style-topiq-r03/nr_r03.pt) · [FR 风格基座](https://github.com/mingxidea/a2-a3-experiments/releases/download/a4-style-topiq-r03/fr_base_r03.pt) · [FR 内容头](https://github.com/mingxidea/a2-a3-experiments/releases/download/a4-style-topiq-r03/fr_r03_content_head.pt)

推理还使用项目固定的官方权重和对应环境。Kodak24 分数与训练数据分开存放，冻结清单同时绑定风格头、内容头、官方 KonIQ 特征骨干及校准系数。[八档验证说明](../kodak-final/README.md) · [GitHub 权重下载](https://github.com/mingxidea/a2-a3-experiments/releases/tag/a4-style-topiq-r03)
