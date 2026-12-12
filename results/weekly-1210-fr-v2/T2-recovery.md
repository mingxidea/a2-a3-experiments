# A7 原始 T2 码流恢复

已从固定提交 `791298958551dbdbf9d0395a5005775a0954ecba` 恢复 `T2_beta25_relaxed` 的训练记录、发送端向量及物理码流。原始双臂归档含 266 个普通文件，下载后的 SHA-256 与上游核验记录一致，为 `fecb0993f7d32d7f300bc8ce87e7ffd6af1de8b88abc683a7d8abd6dfe792c3e`。[原始归档](https://github.com/mingxidea/a2-a3-experiments/blob/791298958551dbdbf9d0395a5005775a0954ecba/results/A7/stage2/training_records.tar.gz) · [上游核验记录](https://github.com/mingxidea/a2-a3-experiments/blob/791298958551dbdbf9d0395a5005775a0954ecba/results/A7/stage2/verification.json)

单臂恢复包 `T2_beta25_relaxed-recovery.tar.gz` 有 134 个普通文件，物理大小 528,394 字节，SHA-256 为 `d81f606530d4d76f3e47c83136f8fa11b3aec9ad8c6792f5acba234b12e9b5ea`。该恢复包由上游双臂归档提取，按 A7 实验根目录解包时文件落在 `stage2/T2_beta25_relaxed/`，包括固定提交中的 `prepared.json`、12 组 `fit/` 中的 `training.json`、`content.bin` 和 `reference.npy`、96 个 `streams/` 物理码流及 `fit_snapshot.py`。[原始清单](https://github.com/mingxidea/a2-a3-experiments/blob/791298958551dbdbf9d0395a5005775a0954ecba/results/A7/stage2/T2_beta25_relaxed/prepared.json)

按 48 条清单记录逐一核对了 installed 和 first-use 码流的 SHA-256 及长度、12 个内容包的 SHA-256，以及每数组 32,768 个小端 float32 系数的 SHA-256。全部一致。本次核验覆盖归档和文件字节，接收端解码与渲染由实验入口执行。
