# 正式风格建模的视觉大模型（VLM）评分归档

本目录归档 `OmniConsistency` 模拟偏好、风格与发送配置筛选、十风格成图适配监督、留出评测以及 `T1` 跨模型复评的全部结构化评分。所有分数均严格对应当时呈现给评者的图像；路径以仓库根目录为基准，图像唯一身份以 `SHA-256` 校验。

---

## 1. `OmniConsistency` 偏好训练与划分

- **[全量逐图评分](../dataset/omni/ratings.csv)**：`2,605` 张风格图 × `22` 个模拟画像 = **57,310** 条 `1–10` 整数分。原始分（[ratings](../dataset/omni/ratings/)）按 [第一阶段盲序](../dataset/omni/anonymous-order.csv) 读取（第 1–52 页每页 50 张，第 53 页 5 张）；画像设定与评分协议见 [raters](../dataset/omni/raters/) 与 [rating-method.md](../dataset/omni/rating-method.md)。
- **[逐图素材索引](../dataset/omni/image-index.csv)**：串联稳定 `id`、两阶段匿名编号、源内容组、使用阶段及原/目标图散列；附 [第一阶段历史划分](../dataset/omni/phase1-split.csv)、[第二阶段盲序](../dataset/omni/phase2-order.csv) 与 [第二阶段冻结划分](../dataset/omni/phase2-split.csv)。
- **十类训练清单**：名册见 [style-roster.csv](../dataset/training/style-roster.csv)（9 类正式入选 + 候补 `Snoopy`，均训练了 FR/NR 偏好头）。[FR 配对清单](../dataset/training/fr/pair-manifest.csv) 含 `1,529` 训练与 `429` 分源开发图；[NR 逐风格清单](../dataset/training/nr/) 另含 `314` 张历史选类图；完整索引标出 `333` 张封存测试图。原始 22 列画像分均完整保留。

---

## 2. 成图评审与训练用途清单

| 用途 | 数据文件 | 规模与说明 |
| :--- | :--- | :--- |
| 风格与发送配置筛选 | [四批逐候选 GPT 分](style-selection-four-batches.csv) | 9 类、60 源、540 道三候选题（`1,620` 条），用于配置选型 |
| 接收图偏好拟合 | [COCO 成图训练标签](receiver-fit-coco.csv) | 10 类、12 源、`360` 条，用于 FR/NR 成图适配 |
| 接收图偏好留出 | [Kodak24 留出标签](receiver-holdout-kodak.csv) | 10 类、24 源、`720` 条，与拟合按源互斥（历史配置筛选曾用 Kodak） |
| 独立技术画质适配 | [模拟画质标签](technical-quality-simulated.csv) · [协议](technical-quality-protocol.json) | `120` 训练 + `60` Kodak 留出，专供无参考画质适配（与风格偏好标签分离） |

- **盲评结构**：依据 [接收图盲评量表](receiver-rubric.md)，以 `1–5` 分评价目标风格匹配，以 `P / M / F` 评价内容保留。每题均含目标风格图（`styled`）、中性图（`neutral`）与异风格干扰图（`decoy`）。`ballot` / `ballot_row` 定位原始记录，`blind_position` 记录原候选位次（无此字段时留空）。同一解码图可复用于多题的中性/干扰项，训练与留出分别对应 `260` 与 `516` 个独立图像路径。
- **跨表关联**：四批选类表的 `t1_question` / `t1_position` 可对接 `T1` 索引（按同图散列对齐至 `T1` 新盲序）；`Snoopy` 候补记录见 COCO 适配表与 `T1` 的 `snoopy12` 题组。技术画质标签基于匿名概览 + 两块原尺寸局部打 `1–5` 分（与同期真人画质标签来源独立）。

---

## 3. `T1` 跨模型复评

[三评者逐图实测表](t1-cross-model.csv) 包含 **694 道题、2,096 条候选**，并列记录历史 GPT 初评、`qwen3.8-flash` 与 `gemini-3.8-flash-official` 的独立复评（每位均完整覆盖 `2,096` 条；GPT 第二独立上下文仅覆盖原生精度题 `56` 条，其余留空）。`T1` 复评用于核验评者分歧与历史结论，模型训练仍使用原始 GPT 标签；表中 `joint` 定义为「风格分 `≥ 3` 且内容为 `P`」。

| 题组 | 候选数 | 复评覆盖范围 |
| :--- | ---: | :--- |
| `four_batches` | `1,620` | 四批历史选类九风格 |
| `locked12` | `324` | 九类锁榜后新源 |
| `snoopy12` | `36` | `Snoopy` 候补新源 |
| `ten_panel` | `60` | 十类开发面板 |
| `native_precision` | `56` | 原生精度 FP32 / Q8 对照 |

> 附表：[T1 输入索引](t1-image-index.csv) · [评者门槛结果](t1-thresholds.csv) · [两两一致性](t1-agreement.csv)

---

## 4. 完整性核验

[verification.json](verification.json) 记录了全部发布文件与关联数据的 `SHA-256`、覆盖范围与样本数，已完成原始画像分/盲序/划分逐值比对、适配与留出标签核验及 `T1` 题目散列校验。本包仅含可读评分与协议，不含 API 原始请求/响应日志或访问凭据。
