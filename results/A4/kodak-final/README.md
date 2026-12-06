# Kodak24 锁模后八档验证

原始清单固定为 `cf686308fca429bbd9e042c56f3af7f981dcfe65` 的 1,920 个编码输出及 24 张参考图。输入核验独立于模型。计算偏好分时需要最终总锁及其由发布者另行提供的 SHA-256。[输入核验回执](verified_inputs.json) · [八档历史指标](../phase0-audit/metric_coverage_report.md)

## 数据与冻结模型

从包含本目录的仓库根目录运行。设置 `OLD_REPO` 指向含旧四档 PNG、技术表及历史源码的完整固定检出，`NEW_ASSETS` 指向包含 `results/render/out` 与 `results/reference` 的八档发布包解压根目录，`D=results/A4/kodak-final`。输入核验读取每一个 PNG 的原始字节，另核对固定历史技术表和八档 DINO 空间分数的摘要。

```sh
python "$D/kodak_final.py" verify-inputs --repo "$OLD_REPO" \
  --inventory "$OLD_REPO/kodak24-lowrate/results/八档逐图评分.csv" \
  --new-assets "$NEW_ASSETS" --output /tmp/kodak-verified.json
```

若在另一台机器推理，可以将同组参数传给 `pack-inputs`，`--output` 指向新的 tar 文件。包中保存 1,944 个原始 PNG 及三份有固定摘要的表。已核验的本轮归档为 903,208,960 字节，SHA-256 为 `8c7f7fceab66e88765a658a71d70eeccdcbebfe446e4a4224c15dbd565564675`。以下命令假设归档已解压到 `INPUTS`。历史四档的成对干预基线来自项目的 `results-fr-r02` 目录。

总锁使用 `a4-evaluation-freeze-v1`，状态为 `locked`。发布根下的 `nr`、`fr`、`content` 项各有 `path` 与 `sha256`。内容项还记录 `selection_receipt_path` 与 `selection_receipt_sha256`。总锁包括有序的 `styles` 与官方 `koniq_sha256`。内容头需与同一 FR 风格基座、同一 KonIQ、同一组有序特征名匹配。实际使用的十个锚点、十个惩罚系数、标定摘要、开发集门槛状态及风格输入几何写入推理回执。

`MODEL_BUNDLE` 指向带有 `results/A4` 的仓库根。1.3 与 1.4 的开发集遴选结束后，用下面的命令从发布的训练产物重建 `results/A4/kodak-final/r03_frozen.json`。生成器验证主种子 `20261120` 的 NR、FR 原始权重、开发集预测及梯度回执，并验证内容头拟合时使用的 FR、内容头主种子原件和逐画像系数。每个模型的 SHA、1.4 选择回执的 SHA 和生成器本身的 SHA 单独记录。命令会打印总锁文件的 SHA。

```sh
python "$D/freeze_models.py" --artifact-root "$MODEL_BUNDLE"
```

默认读取 `phase1-topiq-r03/phase13/runs/phase13_status_both.json` 以及 `phase1-topiq-r03/phase14/final/fr_content_freeze.json`。后者若绑定独立的 FR 遴选回执，请加 `--fr-status results/A4/phase1-topiq-r03/phase13/runs/phase13_status_fr.json`。生成器会逐字段比较该 FR 决定与总回执。当结果选中 `phase12` 时取 1.2 原模型。开发集未达标的诊断快照会保留 `phase13_target_met` 和内容 `selection_status` 的实际值。冻结文件中的实验路径均相对仓库根，重新生成时须得到相同字节。

用发布的两对真实主种子风格权重可回归测试窄头和 1.2 回退、重复生成、错误摘要及未完成遴选的处理。该测试在临时目录使用合成内容头，无需任何 Kodak 图像。

```sh
python "$D/test_freeze_models.py" --artifact-root "$MODEL_BUNDLE"
```

本轮原四个内容头的开发门槛均未通过。完整的降质档内排序扩展训练结果位于 `phase14/rank-refinement/within-degraded/`。最终推理使用独立的 `phase14/final/fr_content_freeze.json`。先重算扩展与原四组的 267 来源配对区间和开发门槛，然后显式指定最终选择回执。

```sh
P=results/A4/phase1-topiq-r03
python "$P/select_content_refinement.py" --phase-root "$MODEL_BUNDLE/$P"
python "$D/freeze_models.py" --artifact-root "$MODEL_BUNDLE" --content-freeze "$P/phase14/final/fr_content_freeze.json"
```

```sh
python "$D/kodak_final.py" score --freeze "$FREEZE" --freeze-sha256 "$FREEZE_SHA" \
  --artifact-root "$MODEL_BUNDLE" --model-repo "$RUNNABLE_REPO" --weight-dir "$OFFICIAL_TOPIQ" \
  --repo "$INPUTS/tables/cf68630" --inventory "$INPUTS/tables/eight_rate.csv" \
  --unified-assets "$INPUTS" --spatial "$INPUTS/tables/dino_spatial_eight_rates.csv" \
  --device cpu --threads 4 --batch-size 4 --output "$RUN"
```

GPU 运行可使用 `--device cuda:0` 并按显存设置批量。推理固定 FP32。每个来源独立缓存，续跑会重新核验权重、所有输入及缓存文件摘要，且要求运行配置一致。各分支用冻结 checkpoint 自带的分辨率、几何和输出头。内容特征始终由官方 KonIQ 的五层 ResNet、256×256 双三次输入得到。

## 条件与统计

每个解码图产生完整、crop80、crop50 和错配四组结果。裁切沿用原实验，对输出图的宽和高分别取 80% 或 50%，居中裁切后双三次插值回原尺寸，匹配参考保持原状。错配只改变参考，按 `kodim01 → … → kodim24 → kodim01` 循环。每组保存 NR 十画像、FR 纯风格十画像、内容分和 FR 单边惩罚联合十画像。未经调参的单边惩罚使用拟合回执里的锚点与系数。

```sh
python "$D/kodak_report.py" --run "$RUN" --freeze "$FREEZE" --freeze-sha256 "$FREEZE_SHA" \
  --inference-receipt-sha256 "$INFERENCE_RECEIPT_SHA" --inventory "$INPUTS/tables/eight_rate.csv" \
  --spatial "$INPUTS/tables/dino_spatial_eight_rates.csv" \
  --old-crop "$RUNNABLE_REPO/results-fr-r02/crop-paired.csv" \
  --old-tiers "$RUNNABLE_REPO/results-fr-r02/kodak-paired.csv"
```

八档比较的主参照为归档的 DINOv2 CLS。每个源图和目标风格有 28 组码率对，共 6,720 对。DINO 打平的对从一致率分母排除，模型打平计零。另报同机 CLS、4×4 空间余弦、原始 patch 余弦第 20 百分位和固定合成分。比较模型时，用同一组 24 源有放回抽样计算 10,000 次配对百分位区间，种子为 `20261120`。NR R01 与 FR R02 在完整八档的原分来自同一版发布表。旧四档的正确/错配及完整/裁切比较均使用各自原归档的成对分数。

逐档摘要 `crop_rate_eval.csv` 有 36 行。八个码率和全体汇总各有四行，分别记录 NR 目标画像、FR 纯风格目标画像、FR 联合目标画像及内容分。每一档有 240 个目标图，列出完整图严格优于 crop80 和 crop50 的胜率、正确参考优于错配的胜率、正确参考减错配的平均分差，以及各自的 24 来源 95% 区间。平分计零胜，同时保留平分数。同档内不计算跨码率一致率，该组列留空。`ALL` 行给出 1,920 张图的干预结果及全部 6,720 个同源同风格码率对与历史 DINO CLS 的一致率。

其余输出为 `kodak_intact.csv`、`kodak_conditions.csv`、`kodak_rate_pairs.csv`、`kodak_report.json` 及 `kodak_report.md`。开发集遴选状态保留在回执，Kodak 数据用于此次外部验证。

## 本轮实际输出与独立复算

本轮总锁 SHA-256 为 `727c4a9a918f1b50a94b607f90c21d0d43302b8ef02d8289d7bacab77ce3e5a7`，GPU 推理回执为 `1fdfe46ce14ee878d8fddc1a71f6ec78d5544a5887e0b1f838679a5b630717bc`。完整逐图表有 1,920 行、96 列，保留历史指标并增加三组十画像预测、一个内容分和三个目标画像分。[冻结清单](r03_frozen.json) · [GPU 推理回执](evaluation/inference_receipt.json) · [八档逐图表](evaluation/kodak24_8rate_full_metrics_r03.csv) · [分来源核验](evaluation/delivery_verification.json)

在仓库根运行以下命令，可直接从已发布的逐图 CSV 复算三种干预胜率、同风格跨码率一致率，以及目标风格与其余九个版本的二选一胜率。该步骤只需 Python 标准库。[独立计数及联合分改判](evaluation/score_recount.json) · [八档验证报告](evaluation/kodak_report.md)

```sh
python3 results/A4/kodak-final/recount_predictions.py \
  --run results/A4/kodak-final/evaluation \
  --history results/A4/phase0-audit/kodak24_8rate_full_metrics.csv
```
