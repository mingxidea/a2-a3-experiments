# 三源独立确证协议

调度选择使用先导源；本次确证固定用未参与该选择的 Kodak24 kodim04、kodim09、kodim18。每源包含 Oil Painting、Vector、Origami、Rick Morty 四种目标风格，以及 R_text、R015、R055、R120、R220 五档，共 60 个配对场景。沿用先导协议按源汇总，再对三个源等权平均。源级经验 bootstrap 枚举三源有放回抽样的 27 种组合。这个区间仅反映三个已测源的重采样变化。

基线取 Kodak24 十二档冻结合并表中的相同 60 行。重新渲染的 S0 图必须与归档图像 SHA-256 一致，候选与 S0 回执还须匹配已安装码包、首次启用码包、内容码帧、解码内容向量、风格向量哈希及逐场景实测 bpp。使用本地源图的 SHA-256 核验归档参考一致。先导 60 个已重新评过的 S0 锚点与归档对齐，R03 的最大绝对差为 2.98×10⁻⁷。候选冻结评测的权重与配置指纹须和先导一致。

每个候选评两种固定做法。单方案直接采用全 60 张候选图。接收端回退仅比较同场景两个实际输出的目标 R03 分数，当候选匹配分低于 S0 超过 0.02 时输出 S0，否则输出候选。原先导门槛原样判定。回退直接用 R03 做选择，同一 R03 门槛是规则内约束。CSD、通用 NR 与全参考指标用于检查其他方面的迁移，真人偏好不在本次实验范围。回退需要两次接收端解码与评分，码包以单次传输计。

[冻结评分队列与原门槛复用](../../../work/weekly-1210-fr/receiver/score_confirmation.py) · [先导门槛](../../../work/weekly-1210-fr/upstream/evaluation/pilot.py) · [冻结十二档原表](https://github.com/mingxidea/a2-a3-experiments/blob/791298958551dbdbf9d0395a5005775a0954ecba/results/A7/metrics-and-complexity/kodak24_12rate_complete_all_metrics.csv)


