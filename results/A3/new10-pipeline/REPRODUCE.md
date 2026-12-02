# 本轮数据和模型的复用

## 风格偏好打分

模型顺序固定为 Vector、Pop_Art、LEGO、Line、Poly、Origami、Oil_Painting、3D_Chibi、Rick_Morty、Ghibli。两个 .pt 文件保存选中的可训练参数。底层 CFANet 使用 PyIQA 实现。环境需提供 PyTorch、NumPy、SciPy、Pillow、requests 及 PyIQA 的依赖。复用该项目归档的 PyIQA 环境时，保留 work/kodak-nr/liqe/vendor 与 work/topiq/vendor 的目录结构。

将官方 KonIQ 和 KADID TOPIQ 权重放入仓库的 `work/topiq/weights/`。文件名分别为 `cfanet_nr_koniq_res50-9a73138b.pth` 和 `cfanet_fr_kadid_res50-2c4cc61d.pth`。冻结清单 `style_topiq_frozen.json` 记录了两套权重、训练脚本、原始评分和划分索引的完整 SHA-256。请保留仓库文件的原始字节和换行。

从仓库根目录运行以下命令。输入 CSV 每行至少有 `image,reference,style` 三列，路径相对仓库根目录；也可以提供 `image_sha256,reference_sha256`。输出含每套模型的十个头、指定目标分数及其在十个头中的名次。

```sh
python results/A3/new10-pipeline/style_topiq_diagnostics.py predict --input images.csv --output predictions.csv
```

已发布的封存结果可直接查看 `topiq_training_report.csv` 和 `style_topiq_test_predictions.csv`。复现训练时先用仓库的 `results/style-modeling-data/dataset/restore_omni.py` 恢复图像，在独立工作副本执行 `style_topiq.py train`。冻结两套头后用 `style_topiq.py test` 进行一次最终测试。生成的测试收据防止在同一实验目录重复开启封存集。

## 接收端与码流

远程渲染复用了上轮 A3 的 21 个 A3R2 拟合结果、冻结 A2 接收端、风格库、Qwen-Image 与 CompressAI rANS 环境。设置 `A3_RD_ROOT` 指向上轮 fit/ 和 render/ 所在目录，`A3_REVIEW_ROOT` 指向旧 review 脚本和 upstream/，`VAA_CODE_ROOT` 指向含输入原图的 full24 基准代码根目录；沿用其 PYTHONPATH。上轮公开的 A2/A3 分卷提供历史实验输入；基础模型权重按原项目版本配置。

| render_new10.py 模式 | 用途 |
| --- | --- |
| `--mode main` | 解码旧内容包、核验两类重叠风格的旧图，然后补渲染其余八类 |
| `--mode reframe` | 只改变 JSON 头编码，对比 21 个内容包的字节数并验证解码相等 |
| `--mode ablate` | 在严格的 0.020 bpp 上限内，用 A3R3 重新拟合并渲染 |
| `--mode refit-a3r2` | 对 A3R2 使用相同预算、训练和选点规则，建立配对对照 |

预装口径以实际 .installed.bin 为准，包含外层内容帧、内容包和请求。首次使用口径以 .first-use.bin 为准，另计实际风格包。分母都是原图像素数。主实验沿用旧回执记录的 native CFG 4、sigma 1、30 步、双路增益 1 和种子 42。

## 核验与重建结果表

从仓库根目录运行。第一行核对接收图、历史复用图、原始内容包、传输封装及回执。第二行从全头评分计算同源同档配对胜率。第三行从已有评分重新生成主表、消融表和曲线。

```sh
python results/A3/new10-pipeline/audit_renders.py --require-complete
python results/A3/new10-pipeline/style_selectivity.py
python results/A3/new10-pipeline/report.py
```

报告脚本还会读取历史评分程序和权重、传统编解码器结果、已恢复的 Kodak 原图。需要重新计算官方指标时使用 `report.py --official`。它按图像与参考 SHA-256、权重和评分协议查找缓存，并为各官方指标启动独立进程。训练、推理和生成请在独立工作副本运行，以保留本次发布的冻结收据和模型。
