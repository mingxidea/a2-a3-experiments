# 路线 A 接收端调度先导

开发面板固定为 3 源、4 风格、5 档。三个 E 方案复用原始档位码流，两个 T2 方案复用 `T2_beta25_relaxed` 的 48 个物理码流和原始 `R_text` 码流。运行时复核 A7 的 S0 等价收据、码流及发送端向量、冻结风格包、输出 PNG 与收据哈希。

在云端逐个运行以下五个方案。可先加 `--verify-only` 核对输入码流。

```bash
a7=/root/a7
out=/root/weekly-1210/fr-v2/dev
for scheme in E1_mild_comp E2_2step_neutral_comp E3_style_preserving_boost T2__Early_content_only T2__E3_style_preserving; do
  python route_a_render.py "$a7" "$out" "$scheme" --t2 "$a7/stage2/T2_beta25_relaxed"
  /tmp/a5-nr-env/bin/python route_a_score.py "$a7" dev \
    --manifest "$out/$scheme/manifest.csv" --image-root "$out/$scheme" \
    --reference-root /root/cloud-storage/A3-kodak24-lowrate-20261205/results/reference \
    --output "$out/$scheme/scores.csv"
done
python route_a_gate.py "$a7/stage1_pilot/S0_baseline/scores.csv" "$early_dev_scores" "$out/route-a-gate.json" \
  --candidate E1_mild_comp "$out/E1_mild_comp/scores.csv" \
  --candidate E2_2step_neutral_comp "$out/E2_2step_neutral_comp/scores.csv" \
  --candidate E3_style_preserving_boost "$out/E3_style_preserving_boost/scores.csv" \
  --candidate T2__Early_content_only "$out/T2__Early_content_only/scores.csv" \
  --candidate T2__E3_style_preserving "$out/T2__E3_style_preserving/scores.csv"
```

`early_dev_scores` 指向现有 60 行 `Early_content_only` 评分。护栏使用与 S0 的逐对均值差，端点用 R015 到 R220 的有利方向增幅。相邻胜率仅计严格改善。若多个 E 方案通过，依次取 PSNR、DINO、LPIPS 端点增幅较高者。T2 结果参与报告，留出验证候选限定为 E1、E2、E3。

仅当开发报告有 `winner`，在新输出目录调用 `route_a_render.py ... "$winner" --holdout-gate "$out/route-a-gate.json"`。随后将评分入口位置参数改为 `holdout`，并用 144 行归档 S0 和 Early 表调用 `route_a_gate.py ... --holdout-gate "$out/route-a-gate.json" --candidate "$winner" "$holdout/$winner/scores.csv"`。

本地接收复核入口为 `route-a-local-review.py <fr-v2 云端结果镜像> <输出目录>`。完整开发 gate 要求三个 E 方案各 60 行带回执的冻结评分。T2 可在评分到齐后追加至 gate 命令，缺失臂在 `missing_optional_t2` 中列出。领取留出任务前可先执行带 `--verify-only` 的留出渲染命令，核对 144 格归档输入和物理码包。
