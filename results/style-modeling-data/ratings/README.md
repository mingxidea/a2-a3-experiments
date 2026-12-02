# 正式风格建模的视觉大模型评分

发布内容包括 OmniConsistency 模拟偏好、风格与发送配置筛选、十风格成图适配监督、留出评估和 T1 跨模型复评。分数对应当时实际呈现给评者的图像。工作区素材路径均以项目根目录为基准，图像身份以 SHA-256 为准。

## OmniConsistency 偏好训练与划分

- [全量逐图评分](../dataset/omni/ratings.csv) 含 2,605 张风格化图、22 个模拟画像，合计 57,310 个 1–10 整数分。[画像原始分数](../dataset/omni/ratings/) 按 [第一阶段盲序](../dataset/omni/anonymous-order.csv) 读取。第 1 至 52 页各有 50 张，第 53 页有 5 张。[画像说明](../dataset/omni/raters/) 逐个记录模型、喜好和观察方式。[共同量表与评分协议](../dataset/omni/rating-method.md)
- [逐图素材索引](../dataset/omni/image-index.csv) 把稳定的 `id`、两个阶段的匿名编号、源内容分组、使用阶段、原图及目标图散列联系起来。另附 [第一阶段历史划分](../dataset/omni/phase1-split.csv)、[第二阶段盲序](../dataset/omni/phase2-order.csv) 和 [第二阶段冻结划分](../dataset/omni/phase2-split.csv)。
- 十个实际训练风格参见 [风格名册](../dataset/training/style-roster.csv)。九类为正式入选，Snoopy 为候补，两者都训练了 FR/NR 风格偏好头。[FR 配对清单](../dataset/training/fr/pair-manifest.csv) 有 1,529 张训练图和 429 张分源开发验证图。[NR 逐风格清单](../dataset/training/nr/) 还列出 314 张历史选类图。完整索引另标出 333 张封存测试图。十类各自使用对应画像的偏好列，原始 22 个分数都保留。

## 成图评审及训练用途

| 用途 | 文件 | 覆盖 |
| --- | --- | --- |
| 风格及发送配置筛选 | [四批逐候选 GPT 分](style-selection-four-batches.csv) | 九类、60 个源、540 道三候选题，共 1,620 条。用于选择配置 |
| 接收图偏好拟合 | [COCO 成图训练标签](receiver-fit-coco.csv) | 十类、12 个源、360 条，实际用于 FR 和 NR 成图适配 |
| 接收图偏好留出 | [Kodak24 留出标签](receiver-holdout-kodak.csv) | 十类、24 个源、720 条。与本轮拟合按源互斥，历史配置筛选曾使用 Kodak |
| 独立的技术画质训练与评估 | [模拟画质标签](technical-quality-simulated.csv) · [画质评分协议](technical-quality-protocol.json) | 120 条训练、60 条 Kodak 留出。供同期无参考画质适配使用，风格偏好头使用上面的偏好标签 |

[接收图盲评量表](receiver-rubric.md) 使用 1–5 分表达目标风格匹配，P/M/F 表达内容保留。训练和留出表中每题均有目标风格图（`styled`）、中性图（`neutral`）和异风格干扰图（`decoy`）。`ballot` 和 `ballot_row` 定位原始结构化评分；`blind_position` 保留原始候选位置，来源没有位置字段时留空。相同解码图可以担任多道题的中性或干扰候选，训练与留出评分条数分别对应 260 和 516 个不同的待评路径。

四批选类表的 `t1_question` 和 `t1_position` 可与 T1 输入索引关联。这里发布的是原有 GPT 评分在 T1 新盲序下按同图散列对齐后的记录。Snoopy 候补的成图记录可在 COCO 适配表及 T1 的 `snoopy12` 题组查看。技术画质标签按匿名概览与两块原尺寸局部打 1–5 分，评价技术损伤。同期真人画质标签属于独立来源。

## T1 跨模型复评

[三评者逐图实测表](t1-cross-model.csv) 含 694 道题、2,096 条候选。保留 GPT 历史初评分、qwen3.8-flash 和 gemini-3.8-flash-official 的独立复评结果，每位评者均覆盖 2,096 条候选。GPT 第二独立上下文只覆盖原生精度题的 56 条候选，其余位置留空。T1 新复评用于比较评者分歧与复核历史结论，训练仍使用前文列出的原始 GPT 标签。表内 `joint` 表示风格至少 3 分且内容为 P。

| 题组 | 候选数 | 复评范围 |
| --- | ---: | --- |
| `four_batches` | 1,620 | 四批历史选类九风格 |
| `locked12` | 324 | 九类锁榜后新源 |
| `snoopy12` | 36 | Snoopy 候补新源 |
| `ten_panel` | 60 | 十类开发面板 |
| `native_precision` | 56 | 原生精度 FP32/Q8 对照 |

[T1 输入索引](t1-image-index.csv) 按题记录匿名槽位、实际候选角色、原图和参照身份。[评者门槛结果](t1-thresholds.csv) · [两两一致性](t1-agreement.csv)

## 核验

[核验记录](verification.json) 包含发布文件和所链接数据文件的 SHA-256、各组覆盖及样本数。已经逐值比对原始画像分数、盲序和划分，核对适配与留出的标签、原始评审记录和实际图像，并核验 T1 题目资产散列。包内含可读评分和协议，不含 API 原始请求、响应日志或访问凭据。
