# Kodak24 新四档评分

从工作区根目录执行。使用既有 R01 Python 3.11+ 环境、匹配冻结版本的 Style-TOPIQ 源码及官方 NR 初始化权重。NR 推理会核对官方初始化权重、冻结清单和 R01 训练脚本的摘要，FR 推理会核对基座的实验元数据和内容头记录的基座摘要。以下路径采用本机归档布局。在服务器上可将 `nr` 和 `base` 指向既有 `server-work/runs` 下的候选权重，将 `head` 指向原 R02 实验的 `output/fit/a05.pt`。设置 `work` 为新实验目录。

```bash
set -euo pipefail
py=style-topiq-r01-training/server-work/venv/bin/python
repo=/root/style-topiq-r01/verified-repo
nr=results-r01/nr-post-attention-b8-e24/best.pt
base=results-r01/fr-transfer-nr-post-attention/best.pt
head=results-fr-r02/fit/a05.pt
nr_sha=73dfd59e658b6a84548fc2ee629fe0c017054570a8db8a6c2a6638e61bcaf348

printf '%s  %s\n' \
  "$nr_sha" "$nr" \
  9dc200756fa7197bbdccf9af0ed66946bd54f07307d77ff9ac040df5eb716fa9 "$base" \
  e4aa58de862734af2d5db75a2f830cfa87743c1a0568cf9a76eccf4572ad6b99 "$head" |
  sha256sum --check

manifest="$work/render/rows.json"
"$py" kodak24-lowrate/score_results.py prepare \
  --manifest "$manifest" --asset-root "$work" --output "$work/scoring-input.csv"

"$py" style-topiq-r01-training/topiq_predict.py \
  --repo "$repo" --checkpoint "$nr" --checkpoint-sha256 "$nr_sha" \
  --asset-root "$work" --input "$work/scoring-input.csv" --output "$work/nr.csv" --device cuda

"$py" fr-r02/fr_predict.py \
  --repo "$repo" --base "$base" --head "$head" \
  --asset-root "$work" --input "$work/scoring-input.csv" --output "$work/fr.csv" --device cuda

"$py" kodak24-lowrate/score_results.py summarize \
  --manifest "$manifest" --asset-root "$work" --nr "$work/nr.csv" --fr "$work/fr.csv" \
  --old-manifest fr-r02/archive/kodak24/inventory.json \
  --old-nr results-r01/kodak24/nr.csv --old-fr results-fr-r02/Kodak24-FR.csv \
  --output "$work/scoring-summary"
```

- `scores.csv` 包含新四档的 960 条逐图记录，保留每个模型的十个画像分和目标画像分，以及独立的 FR 内容头分数。
- `rate_summary.csv` 包含八档总体和分风格均值。逐图 bpp 按该图实际字节数乘 8 并除以原图像素；旧档首次使用字节数从原归档全精度 bpp 还原。
- `source_pairs.csv` 按相同的 24 张源图配对，分别报告每张源图的总体和各风格新旧四档平均差。每张源图总体两边各 40 条，每种风格两边各 4 条。码率组均值差反映不同档位组合。
- `style_win_fraction` 用同源同档的同一个目标画像头比较匹配风格输出与其余九种输出，平局计半分。逐图 CSV 保留原始分便于复算。
