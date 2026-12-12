# 发布文件与复现范围

本目录包含逐图冻结评分、校验回执、实验与复核程序、码率审计、报告及已汇总的对照图。使用 `sha256sum -c SHA256SUMS` 校验本目录。冻结评分、原始回执、汇总数据和既有图件按原字节发布。此处的 `verification.log` 记录原环境中的实物码流和原始 PNG 核验。

发布时更新了 README、路线 A 审阅和 T2 来源说明中的导航、归档引用及实验状态。留出分档审阅为事后派生结果。逐档 CSV 和图沿用审阅原件，绘图脚本调整了数据路径，可在装有 Matplotlib 的环境中执行 `python progress-review/plot-holdout-e3-by-rate.py`。原始绘图使用微软雅黑，其他环境的字形可能随本地字体变化。完整渲染和实物重验需要评分回执中记录的源图、码流、模型和实验环境。

T2 双臂归档使用[固定提交的上游原件](https://github.com/mingxidea/a2-a3-experiments/blob/791298958551dbdbf9d0395a5005775a0954ecba/results/A7/stage2/training_records.tar.gz)。单臂恢复归档沿用 [T2 来源与原哈希](T2-recovery.md)。留出资格归档以解包后的两个原字节回执发布。原始 PNG、实物码流、模型权重和本地运行环境不随结果发布。

原发布前文件的 SHA-256 摘录如下，供追溯更新前的报告与归档。

- `README.md` · `80e5bc3f4ddcfbc9e8adb1260b6d0a9eb4887bea9abe28943a59dfdb08630afc`
- `route-a-stage-review.md` · `dda8f3183dc97fef1b3923477cc8dc004227f468852257d8cd08f30bb9744acc`
- `T2-recovery.md` · `996866335e73346a58dab3f91468827454d193fd9f5f4ac4f7835f8caf4aa443`
- `T2-training_records.tar.gz` · `fecb0993f7d32d7f300bc8ce87e7ffd6af1de8b88abc683a7d8abd6dfe792c3e`
- `T2_beta25_relaxed-recovery.tar.gz` · `d81f606530d4d76f3e47c83136f8fa11b3aec9ad8c6792f5acba234b12e9b5ea`
- `route-a-holdout-qualification.tar.gz` · `de8a34474200fa619915b82b83ca06cfbd301c72162e1713630600fa747eb417`
- 原绘图脚本 · `cf0fd259f1dc5d73b7083698fe355675c26e7da27153bea7f54e2b98e806ec3f`
