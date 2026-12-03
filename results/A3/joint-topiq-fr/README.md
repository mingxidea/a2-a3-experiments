# 参考图错配与联合偏好

本轮用冻结的 DINOv2 构造内容标定值，把它与十个模拟风格画像分数按 0.4、0.6 的指数合成联合标签。在 333 个封存目标上，选定模型的正确参考图相对错配参考图平均高出 0.4124，配对胜率为 99.94%。匹配对联合排序 SRCC 为 0.7158，纯风格排序 SRCC 为 0.5755，两项低于预设门槛。完整对照和逐图预测均已保留，Kodak24 的正式 v2 列留空。[实验报告](joint_fr_training_report.md) · [封存收据](joint_fr_test_receipt.json)

## 复现顺序

从仓库根目录另建实验副本。保留前一轮 `new10-pipeline`、正式训练数据、原照与冻结基础权重的相对路径。新副本的 `joint-topiq-fr` 目录先只放本轮 Python 源码，以免复跑改写归档的收据。输入包括已还原并校验 SHA-256 的 OmniConsistency 配对图、COCO 外部核查样本、历史 Style-TOPIQ-NR/FR v1、DINOv2 和 TOPIQ 权重。[正式数据与划分](../../style-modeling-data/dataset/README.md)

~~~sh
python results/A3/joint-topiq-fr/joint_data.py
python results/A3/joint-topiq-fr/extend_tier_c.py
python results/A3/joint-topiq-fr/train_joint.py --epochs 12 --batch 8 --output /path/to/candidate-weights
~~~

第一步只在训练集取标定分位数，并生成训练与开发配对。第二步只对尚未落入内容中间带的样本继续确定性扰动搜索。第三步比较三个注意力分支并在开发集选轮次。本轮三个分支均未通过全部开发门槛，随后才执行下方已登记的风格先验对照。它以同一批开发数据固定组合与权重，封存集在组合冻结后评估一次。

~~~sh
python results/A3/joint-topiq-fr/joint_nr_skip.py --source /path/to/candidate-weights
~~~

发布状态、分组泄露核查以及保留在本地用于审计的候选权重哈希见[核验记录](verification.log)。测试后没有再据此调整权重或阈值。
