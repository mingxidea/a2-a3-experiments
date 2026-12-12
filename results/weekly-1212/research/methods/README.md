# 方法、证据与复核边界

本轮按 [Scientific Critical Thinking 1.5](https://github.com/K-Dense-AI/scientific-agent-skills/tree/06ce43d059369d7e1d7c3dad9f9df57c120f9368/skills/scientific-critical-thinking) 的步骤核查人群与实验单位、对照、效应量和偏差，再用 [Hypothesis Generation 2.4](https://github.com/K-Dense-AI/scientific-agent-skills/tree/06ce43d059369d7e1d7c3dad9f9df57c120f9368/skills/hypothesis-generation) 列出竞争解释、可区分的预测、控制和不确定结局。两项均来自 K-Dense 的 Scientific Agent Skills，固定版本为 `06ce43d059369d7e1d7c3dad9f9df57c120f9368`。采用其中适用于图像实验的部分，未对工程筛查套用临床证据等级。

Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). [Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents](https://arxiv.org/abs/2609.00065). arXiv，检索时为第 2 版。该文提供流程来源，不能验证本项目结果。

## 实际核查

| 文件 | 核查内容 | 尚不能回答的问题 |
|---|---|---|
| [evidence.csv](evidence.csv) 和 [search.json](search.json) | 九条项目或文献记录、检索日期、检索边界和适用性限制 | 定向检索无法确定首创性，论文提出的方法仍需在本项目验证 |
| [predictions.csv](predictions.csv) | 五项候选解释及其竞争预测、反例和不确定结果 | 单次观察不能识别唯一机制 |
| [measurements.json](measurements.json) | 八项测量、干预及对照的口径、状态和证据缺口 | 人眼量表、测量可比性、跨源重复性和实际意义界限仍待确认 |

OBS1 指[六源实验](../../six/README.md)，OBS2 指[开发消融](../../development/README.md)。H1 至 H3 对应目标风格变弱、竞争风格变强和图源或种子异质性。H4 与 H5 区分内容系数效应和混合权重或交互。NC-PAIR 为同图伪分组，NC-REPLAY 为固定配置重复。A-NEW 与 A-FACT 的具体定义见[研究方案](../README.md)。

## 运行回执

在本地以 Python 3.12 调用上述固定版本的三个标准库程序，只读取本目录的公开方法记录。未联网运行校验程序，未传输任何个人回传。下表中的名称对应原程序返回的 `status`。三项均无结构错误，未传入额外的整套研究登记文件。

| 程序 | 运行状态 |
|---|---|
| audit_evidence_ledger.py | VALID_FOR_HUMAN_SOURCE_REVIEW |
| validate_prediction_matrix.py | VALID_FOR_HUMAN_REVIEW |
| check_operationalization.py | VALID_WITH_MEASUREMENT_GAPS |

可在本目录按下列方式复查，`SKILL_DIR` 指向上面固定版本的 hypothesis-generation 目录。项目默认离线复核不要求额外下载这些工具。

```sh
python3 -B "$SKILL_DIR/scripts/audit_evidence_ledger.py" evidence.csv search.json
python3 -B "$SKILL_DIR/scripts/validate_prediction_matrix.py" predictions.csv
python3 -B "$SKILL_DIR/scripts/check_operationalization.py" measurements.json
```

上述状态表示数据结构完整，测量清单还记录了开放问题。流程检查没有验证假设真伪、样本量充分性、量表有效性或伦理审批。项目研究者负责最终方案和招募决定。AI 辅助了数据复算、定向检索、假设整理与实验清单设计，未代替人类提交评价。
