# 风格建模数据集

本包包含项目自产的风格偏好标签、匿名编号、内容分组及固定训练划分。公开仓库范围为清单、评分和恢复工具。训练图像由恢复工具按固定上游版本逐图下载并校验 SHA-256。

## 正式 OmniConsistency 数据

- [完整逐图索引](omni/image-index.csv) 包含 2,605 个风格化目标与原图配对，覆盖上游 22 个作者风格。每行有目标和原图下载地址、预期字节数与 SHA-256、素材相对路径、内容组、两个阶段的匿名编号和最终训练用途。按路径计 5,210 个 PNG，总计 7,937,663,205 字节。不同路径可引用相同内容。
- [第一阶段全量标签](omni/ratings.csv) 含 2,605 行 × 22 位模拟偏好画像，共 57,310 个整数评分，范围 1–10。原匿名顺序见 [anonymous-order.csv](omni/anonymous-order.csv)，原始分数与画像说明见 [ratings](omni/ratings/) 和 [raters](omni/raters/)。[第一阶段历史划分](omni/phase1-split.csv) 为 train 1,828 / val 388 / test 389。
- [第二阶段冻结划分](omni/phase2-split.csv) 为 train 1,958 / val 314 / test 333，匿名顺序见 [phase2-order.csv](omni/phase2-order.csv)。实际 TOPIQ 训练又按源组从 1,958 张拆出 train 1,529 张（1,070 组）与 dev 429 张（267 组）。余下 314 张为历史选类，333 张为封存测试。
- [FR 配对清单](training/fr/pair-manifest.csv) 包含 1,958 个实际 train/dev 图像对及 10 类评分列。[NR 清单](training/nr/) 的每类 2,272 行由同一批 1,529 train、429 dev 及 314 历史选类组成，图像由 10 类共享。全参考读风格目标图和未风格化原图，无参考只读目标图。标签衡量模拟风格偏好。
- [实际风格名册](training/style-roster.csv) 含 Fabric、Oil_Painting、Van_Gogh、Picasso、Jojo、Poly、Pop_Art、Line、Rick_Morty 九类和候补 Snoopy。训练文档和清单中的十类包括候补。

从本包目录运行 Python 3.11 或更新版本。目的盘需有至少 8 GB 可用空间。省略筛选参数会恢复全部来源与风格图，本包内的表路径按待恢复根目录解释。

~~~sh
python restore_omni.py --asset-root /path/to/asset-root --limit 1
python restore_omni.py --asset-root /path/to/asset-root --split train --split dev
python restore_omni.py --asset-root /path/to/asset-root
python restore_omni.py --asset-root /path/to/asset-root --verify-only
~~~

对已有工作区可直接用 --verify-only 核对。如需从已验证工作区复制到另一磁盘，可增加 --mirror 指向原工作区。恢复以二进制写入临时文件，散列和文件长度通过后提交。已有正确文件会被复用。本地原件已核对 5,210/5,210 条散列，网络恢复测试见 [验证记录](verification.json)。

## 实际接收图适配清单

[COCO 适配训练清单](training/receiver-coco-train.csv) 有 12 个源、360 条 1–5 分模拟标签、260 个不同解码图路径和 12 张参考图。原实验另有 Kodak24 评测划分。不同风格可复用同一个图像。清单含原始相对路径及 SHA-256，载荷由原项目试验生成。Omni 的逐图恢复程序覆盖 Omni 原图与目标图。COCO 参考图可运行 python restore_omni.py --dataset coco-reference --asset-root /path/to/asset-root 按固定 val2017 图像地址恢复，也可用同样的 --verify-only 对现有工作区验真。接收图需要现有项目载荷，或用原项目试验配置重新运行接收端并复核哈希。[接收图本地资产索引](training/receiver-coco-assets.csv) 将 260 个正式训练输出映射到原照片、文件长度和 SHA-256，全部本地核验。

## 来源与再分发

- OmniConsistency 固定在 e94c0159f71b93aa24786b737efb91a44704a4b5。作者数据卡标记 MIT。公开镜像上游内容时应保留可适用的原许可和归属，并确认参考图片等可能具有的额外权利。本包以固定逐图链接与校验值提供上游字节，不重复分发约 7.94 GB 的图像目录。[上游固定版本数据卡](https://huggingface.co/datasets/showlab/OmniConsistency/blob/e94c0159f71b93aa24786b737efb91a44704a4b5/README.md)
- COCO 官方对标注采用 CC BY 4.0，图像权利仍归各图权利人。[逐图归属与许可表](training/receiver-coco-attribution.csv) 核对官方 val2017 图像记录和摄影者 Flickr 原页。4 张源照片的 COCO 和 Flickr 记录一致标记 CC BY 2.0，关联 87 个正式适配输出。对应原照片的初步归属条件已核对，接收图还涉及项目风格资产的权利。4 张源图（88 个输出）在 COCO 记录为 BY-NC-SA，1 张（21 个输出）为 BY-NC，3 张（64 个输出）为 BY-NC-ND。COCO 499266 的现行 Flickr 标记与历史记录不同，另两张原 Flickr 页面未取得署名。衍生接收图目前只列元数据。[COCO 条款](https://cocodataset.org/dataset/termsofuse.htm) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)
- 早期 DiffusionDB 画像实验来自独立数据管线，上游公开为 CC0。它未用于本包的 TOPIQ 训练。[DiffusionDB 数据卡](https://huggingface.co/datasets/poloclub/diffusiondb)
