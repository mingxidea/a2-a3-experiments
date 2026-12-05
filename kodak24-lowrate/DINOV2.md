# Kodak24 DINOv2 语义相似度

按旧 960 条归档复用固定的 `facebook/dinov2-base`。获取对应权重的可复现仓库修订为 `c73891fc3a90e8fe9ffead361cec7058e0319f03`。三个文件放在固定评估仓库的 `work/models/sc/dinov2-base/`，也可以链接到已有只读权重缓存。归档以文件摘要标识模型资产。

| 文件 | SHA-256 |
| --- | --- |
| [model.safetensors](https://huggingface.co/facebook/dinov2-base/resolve/c73891fc3a90e8fe9ffead361cec7058e0319f03/model.safetensors) | `d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841` |
| [config.json](https://huggingface.co/facebook/dinov2-base/resolve/c73891fc3a90e8fe9ffead361cec7058e0319f03/config.json) | `f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70` |
| [preprocessor_config.json](https://huggingface.co/facebook/dinov2-base/resolve/c73891fc3a90e8fe9ffead361cec7058e0319f03/preprocessor_config.json) | `14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828` |

原版 [评分器](https://github.com/mingxidea/a2-a3-experiments/blob/8996816a23c95a3c0af8db90f122f9b0b1f2364d/results/A3/rd-k32768/score.py) 的 SHA-256 为 `0fefbaaeae26e6d99419f084402c7481ab3212d7c3e877c0b50c910786bc7fa9`。评分器将输出和参考图转为 RGB，同批交给 `AutoImageProcessor`。配置要求双三次插值缩放短边到 256、中央裁剪 224×224、乘以 1/255，再用 RGB 均值 (0.485, 0.456, 0.406) 与标准差 (0.229, 0.224, 0.225) 归一化。模型在评估和推理模式下取 `last_hidden_state[:, 0]` 的 CLS 向量，然后计算二者余弦相似度。

## 运行

在有固定仓库和权重的机器上，用带 PyTorch、Transformers、Safetensors、Pillow 及原版评分器依赖的 Python 3.11+ 环境运行。原版 worker 自动选择 CUDA 或 CPU。以下示例使用旧评分输入 CSV 中的云盘路径。若原图及四张对照输出位于旧归档记录的仓库路径，省略 `--old-input` 并设置相应的 `--old-asset-root`。

```bash
"$py" kodak24-lowrate/dinov2_scores.py \
  --repo "$repo" --manifest "$work/render/rows.json" --asset-root "$work" \
  --old-input results-r01/kodak24-input.csv --old-asset-root /root/cloud-storage \
  --output "$work/dinov2"
```

评分先用四张旧输出做正对照，覆盖原四档。每一对图片、参考图必须匹配归档 SHA-256，并和旧余弦相似度相差至多 0.0001。对照和新批使用各自的原版逐条缓存，重新执行相同命令可复用。报告输出两批逐图分数、八档均值、24 源图分组差及总体和逐风格的 95% 配对百分位区间。配对以源图为抽样单位，每次重采样 24 张源图，默认 10,000 次。同一源图在每批有四个不同档位，区间描述新旧档位组的平均分差。

## 相邻码率档收益

完成画像评分和 DINOv2 评分后，用逐图记录生成按实测预装 bpp 排序的八档总表。

```bash
"$py" kodak24-lowrate/rate_gains.py \
  --scores "$work/scoring-summary/scores.csv" \
  --dinov2 "$work/dinov2/dinov2_scores.csv" \
  --output "$work/rate-gains"
```

- `rate_points.csv` 每档 240 条图，列出预装和首次使用实测 bpp、DINOv2、NR 与 FR 目标画像分、FR 内容头分。
- `adjacent_intervals.csv` 列出相邻七对的两端均值、后档减前档的差值和按源图重采样的 95% 区间。每对在每张源图上先对同样的十种风格取均值，默认使用 10,000 次配对 bootstrap。
- `adjacent_source_deltas.csv` 保留每对码率在 24 张源图上的六项差值。筛选 `from_tag=R015` 和 `to_tag=R020` 即可查看对应区间和逐源差值。
- `same_style_order.csv` 比较同一源图、同种目标风格的两个实际码率版本。八档共有 6,720 对。表中给出 NR 目标画像分、FR 综合画像分、FR 内容头各自与 DINOv2 内容排序的一致对数、分母和按 24 张源图重采样的 95% 区间。DINOv2 打平的对从分母剔除，模型打平计为未命中。可单独读取任意两档或历史四档。
