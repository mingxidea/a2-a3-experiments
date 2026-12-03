# `Style-TOPIQ-FR v2`：参考错配修复与联合偏好训练

本轮利用冻结 `DINOv2` 构造风格中性内容标定值 $c \in [0, 1]$，与十类模拟风格画像分 $s_k$ 按加权几何平均（风格 `0.6` / 内容 `0.4`）合成联合目标标签。

- **封存测试核心结果（333 个目标 / 999 个配对）**：
  - 参考错配识别彻底修复：正确参考相对错配参考平均高出 **`+0.4124`**，配对胜率 **`99.94%`**；
  - 匹配对联合排序 `SRCC = 0.7158`（门槛 `0.72`）、纯风格排序 `SRCC = 0.5755`（门槛 `0.65`）——**两项低于发布门槛，模型发布已按规程拦截**，Kodak24 正式主表 `v2` 列保留空值。

> 详细数据：[训练与封存报告](joint_fr_training_report.md) · [一次性测试收据](joint_fr_test_receipt.json) · [核验记录](verification.log)

---

## 复现步骤

请从仓库根目录另建独立工作副本（保留 `new10-pipeline`、正式数据集、原照与冻结基础权重的相对路径；新副本的 `joint-topiq-fr` 目录仅拷贝本轮 Python 脚本，避免覆写归档收据）。输入依赖包括已还原并校验 `SHA-256` 的 `OmniConsistency` 配对图、COCO 外部核验样本、历史 `Style-TOPIQ-NR/FR v1`、`DINOv2` 与 `TOPIQ` 官方权重（数据还原见 [正式数据与划分](../../style-modeling-data/dataset/README.md)）：

```sh
python results/A3/joint-topiq-fr/joint_data.py
python results/A3/joint-topiq-fr/extend_tier_c.py
python results/A3/joint-topiq-fr/train_joint.py --epochs 12 --batch 8 --output /path/to/candidate-weights
```

1. `joint_data.py`：仅在训练集上计算内容标定分位数，并生成训练与开发配对；
2. `extend_tier_c.py`：对尚未落入中间内容带的样本继续确定性参考扰动搜索；
3. `train_joint.py`：训练并对比三个端到端注意力分支并在开发集选轮次。

因三个预定分支均未通过全部开发门禁，随后执行已登记的冻结 NR 风格先验跳接对照（基于同一开发集固定组合并冻结后，对封存集一次性评估）：

```sh
python results/A3/joint-topiq-fr/joint_nr_skip.py --source /path/to/candidate-weights
```

> 发布状态、防泄露核查与本地审计权重哈希见 [核验记录](verification.log)；封存测试打开后未进行任何调参或阈值修改。
