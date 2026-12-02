# Tech-TOPIQ-NR 技术画质适配

使用冻结的官方 TOPIQ-NR KonIQ 权重，在 CPU 上提取 CFANet 最终线性层前特征。输入只含待评图像，采用 EXIF 方向修正、RGB、双三次缩放至 256×256。对 12 个 COCO 来源的 120 张成图拟合带未惩罚截距的岭回归，正则系数预先固定为 10。参数写盘之后才提取 6 个 Kodak 来源的 60 张图并作留出评价。两边源 ID 与图像 SHA-256 均无交集。标签均来自历史单个模拟技术画质评者，范围 1–5。

| Kodak 留出 | SRCC | PLCC | RMSE |
|---|---:|---:|---:|
| 冻结官方 TOPIQ-NR | 0.158 | 0.135 | 0.924 |
| Tech-TOPIQ-NR | 0.280 | 0.275 | 0.871 |
| 训练集标签中位数 4 | — | — | 0.806 |

这个留出集的排序和线性相关性均上升，绝对分误差仍高于训练集常数基线。全部 180 条逐图结果、训练与留出汇总、冻结设置和拟合参数分别见 [predictions.csv](predictions.csv)、[summary.csv](summary.csv)、[protocol.json](protocol.json)、[head.npz](head.npz)。此分支用于独立技术画质适配验证。
