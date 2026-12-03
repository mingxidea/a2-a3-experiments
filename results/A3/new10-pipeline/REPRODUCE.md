# `new10-pipeline` 数据与模型复现指南

## 1. `Style-TOPIQ` 偏好模型推理与复训

- **固定十类顺序**：`Vector`, `Pop_Art`, `LEGO`, `Line`, `Poly`, `Origami`, `Oil_Painting`, `3D_Chibi`, `Rick_Morty`, `Ghibli`。
- **权重与依赖**：两个 `.pt` 文件仅保存选定可训练参数，底层 `CFANet` 基于 `PyIQA`。需安装 `PyTorch`、`NumPy`、`SciPy`、`Pillow`、`requests` 及 `PyIQA` 依赖；复用项目归档环境时请保留 `work/kodak-nr/liqe/vendor` 与 `work/topiq/vendor` 目录结构。
- **官方基座权重**：将 KonIQ 与 KADID 官方权重放入 `work/topiq/weights/`：
  - `cfanet_nr_koniq_res50-9a73138b.pth`
  - `cfanet_fr_kadid_res50-2c4cc61d.pth`
  - 冻结清单 `style_topiq_frozen.json` 记录了权重、训练脚本、原始评分与划分索引的 `SHA-256`，请勿改动仓库文件字节与换行符。

### 推理命令（仓库根目录运行）
输入 CSV 至少含 `image,reference,style` 三列（相对仓库根目录），可选 `image_sha256,reference_sha256`；输出包含两套模型的全部 10 个输出头、目标分及其排名：

```sh
python results/A3/new10-pipeline/style_topiq_diagnostics.py predict --input images.csv --output predictions.csv
```

### 复现训练与封存测试
已发布封存结果可直接查阅 `topiq_training_report.csv` 与 `style_topiq_test_predictions.csv`。如需从头复训：
1. 运行 `results/style-modeling-data/dataset/restore_omni.py` 还原图像；
2. 在**独立工作副本**中执行 `style_topiq.py train`；
3. 冻结双头后执行一次 `style_topiq.py test`（测试收据会阻止在同一目录重复开启封存集）。

---

## 2. 接收端渲染与码流模式

远程渲染复用上轮 A3 的 21 份 `A3R2` 拟合结果、冻结 A2 接收端、风格库、`Qwen-Image` 与 `CompressAI` rANS 环境。配置环境变量：
- `A3_RD_ROOT`：上轮 `fit/` 与 `render/` 目录；
- `A3_REVIEW_ROOT`：旧 `review` 脚本与 `upstream/`；
- `VAA_CODE_ROOT`：含输入原图的 `full24` 基准代码根目录（沿用其 `PYTHONPATH`）。

历史输入见已发布的 A2/A3 Release 分卷，基础权重按原项目版本配置。

| `render_new10.py` 模式 | 功能说明 |
| :--- | :--- |
| `--mode main` | 解码旧内容包、核验两类重叠风格旧图，并补渲染其余八类 |
| `--mode reframe` | 仅更换 JSON 头编码，统计 21 包字节变化并校验解码一致 |
| `--mode ablate` | 在严格 `0.020 bpp` 上限内以 `A3R3` 重拟合与渲染 |
| `--mode refit-a3r2` | 对 `A3R2` 执行同预算、同训练与选点规则，构建配对对照 |

> 预装口径以 `.installed.bin`（外层内容帧 + 内容包 + 风格请求）为准，首次使用以 `.first-use.bin`（另计风格包）为准，分母均为原图像素数。主实验沿用原生 `CFG=4`、`sigma=1`、`30 steps`、双增益 `1`、`seed=42`。

---

## 3. 核验与结果表重建（仓库根目录运行）

依次完成接收图/码流/回执审计、同源同档配对胜率计算，以及主表/消融表/曲线重建：

```sh
python results/A3/new10-pipeline/audit_renders.py --require-complete
python results/A3/new10-pipeline/style_selectivity.py
python results/A3/new10-pipeline/report.py
```

如需重算官方冻结指标，运行 `report.py --official`（按图像与参考 `SHA-256`、权重与协议查找缓存，并为各官方指标启动独立进程）。所有训练、推理与生成操作建议在独立工作副本中执行，以保护已发布的冻结模型与测试收据。
