# 风格建模正式数据集与还原说明

本目录归档项目自产的风格偏好标签、匿名盲评编号、内容分组索引与冻结训练划分。仓库仅分发清单、评分与还原脚本；原始训练图像需通过配套工具按锁定上游版本逐图拉取并校验 `SHA-256`。

---

## 1. 正式 `OmniConsistency` 数据与划分

- **[完整逐图索引](omni/image-index.csv)**：收录 **2,605** 对风格化目标图与原图（覆盖上游 22 类作者风格），记录下载地址、预期字节数、`SHA-256`、相对路径、内容组、两阶段匿名编号及最终用途。按路径计共 `5,210` 个 PNG，总计 `7,937,663,205 B`（不同路径可能引用相同内容）。
- **[第一阶段全量标签](omni/ratings.csv)**：`2,605 行 × 22 位模拟画像` = **57,310** 条 `1–10` 整数偏好分。盲评顺序见 [anonymous-order.csv](omni/anonymous-order.csv)，原始分与画像说明见 [ratings](omni/ratings/) 与 [raters](omni/raters/)，历史划分为 [phase1-split.csv](omni/phase1-split.csv)（`train 1,828 / val 388 / test 389`）。
- **[第二阶段冻结划分](omni/phase2-split.csv)**：`train 1,958 / val 314 / test 333`（盲序见 [phase2-order.csv](omni/phase2-order.csv)）。正式 `TOPIQ` 训练进一步按内容源组互斥将 `1,958` 拆分为 `train = 1,529`（`1,070` 组）与 `dev = 429`（`267` 组）；其余 `314` 张为历史选类、`333` 张为封存测试。
- **训练清单**：
  - [FR 配对清单](training/fr/pair-manifest.csv)：`1,958` 对 `train/dev` 图像及 10 类评分列（输入目标图 + 原图）；
  - [NR 清单](training/nr/)：每类 `2,272` 行（`1,529 train + 429 dev + 314` 历史选类，10 类共享图像，仅输入目标图）；
  - [实际风格名册](training/style-roster.csv)：9 类正式风格（`Fabric`、`Oil_Painting`、`Van_Gogh`、`Picasso`、`Jojo`、`Poly`、`Pop_Art`、`Line`、`Rick_Morty`）+ 候补 `Snoopy`（清单中的十类包含候补）。

### 图像还原命令（Python 3.11+，目标盘至少预留 `8 GB`）

```sh
python restore_omni.py --asset-root /path/to/asset-root --limit 1
python restore_omni.py --asset-root /path/to/asset-root --split train --split dev
python restore_omni.py --asset-root /path/to/asset-root
python restore_omni.py --asset-root /path/to/asset-root --verify-only
```

- 省略 `--split` 将还原全部图像；已有工作区可直接用 `--verify-only` 验真，或通过 `--mirror` 从已验证工作区镜像复制。
- 写入采用临时文件原子提交（长度与 `SHA-256` 双校验通过后落盘），本地原件已完成 **`5,210/5,210`** 条校验，网络还原记录见 [verification.json](verification.json)。

---

## 2. 接收图适配清单（COCO）

- **[COCO 适配训练清单](training/receiver-coco-train.csv)**：含 `12` 个源、`360` 条 `1–5` 分模拟标签、`260` 个独立解码图路径与 `12` 张参考图（原实验另设 Kodak24 评测划分，不同风格可复用同一图像）。
- **资产还原**：COCO 参考图可通过 `python restore_omni.py --dataset coco-reference --asset-root /path/to/asset-root` 按固定 `val2017` 地址拉取并用 `--verify-only` 验真；接收图需复用项目既有载荷或按原配置重跑接收端并复核哈希。260 个正式训练输出的映射与哈希均在 [receiver-coco-assets.csv](training/receiver-coco-assets.csv) 完成本地核验。

---

## 3. 上游来源与许可说明

- **`OmniConsistency`**：锁定提交 `e94c0159f71b93aa24786b737efb91a44704a4b5`（数据卡标注 MIT）。本包仅提供固定链接与校验和，不重复分发约 `7.94 GB` 原始图像；二次分发请保留原许可与归属并核实参考图权利。详见 [上游数据卡](https://huggingface.co/datasets/showlab/OmniConsistency/blob/e94c0159f71b93aa24786b737efb91a44704a4b5/README.md)。
- **COCO**：官方标注遵循 `CC BY 4.0`，图像版权归原摄影者。[逐图归属与许可表](training/receiver-coco-attribution.csv) 核对了 `val2017` 与 Flickr 原页：`4` 张源图（关联 `87` 个输出）两端一致标注 `CC BY 2.0`，`4` 张（`88` 个输出）为 `BY-NC-SA`，`1` 张（`21` 个输出）为 `BY-NC`，`3` 张（`64` 个输出）为 `BY-NC-ND`；`COCO 499266` 现行 Flickr 标记与历史记录不一致，另 2 张原页未取得署名，衍生接收图当前仅列元数据。详见 [COCO 条款](https://cocodataset.org/dataset/termsofuse.htm) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)。
- **`DiffusionDB`**：早期画像试验来自独立管线（CC0），**未用于本包 TOPIQ 训练**。[DiffusionDB 数据卡](https://huggingface.co/datasets/poloclub/diffusiondb)。
