# A7 先导评测

每个方案的 manifest 包含 3 张源图 × 4 种风格 × 5 档码率。score.py 逐图核对图像与接收回执的 SHA-256，调用 A6 的 free 模式，再用 Stage 0 的同一实现计算四项 FR。下例适用于本次云机的目录布局。

```sh
export A6_CLIPCSD_CLI=/root/a7/inputs/reproduce/clipcsd/clip_csd_a6.py
export A6_LPIPS_CLI=/root/a7/inputs/reproduce/lpips/lpips_a6.py
export CLIPCSD_ROOT=/root/a7/clipcsd/root
export A6_LPIPS_HUB=/root/a7/models/hub
pilot=/root/a7/stage1_pilot
scorer=/root/a7/evaluation
ref=/root/cloud-storage/A3-kodak24-lowrate-20261205/results/reference
score_scheme() {
  /tmp/a5-nr-env/bin/python "$scorer/score.py" \
    --manifest "$pilot/$1/manifest.csv" --output "$pilot/$1/scores.csv" \
    --evaluator /root/a7/inputs/evaluate_ultralow.py \
    --reference-root "$ref" --image-root /root/a7
}
score_scheme S0_baseline
/tmp/a5-nr-env/bin/python "$scorer/pilot.py" equivalence \
  --scores "$pilot/S0_baseline/scores.csv" --manifest "$pilot/S0_baseline/manifest.csv" \
  --archive-fr /root/a7/stage0/baseline_12rate_fr_full.csv \
  --archive-frozen /root/a7/archive_frozen.csv --output "$pilot/s0_equivalence.json"
```

S0 与旧归档逐图配对，使用 PSNR 和 DINO_mix 的配对均值差作复验，同时报告最大绝对误差。S0 通过后，逐一渲染余下五种方案并调用 score_scheme。六张 scores.csv 完整后运行门禁。

```sh
/tmp/a5-nr-env/bin/python "$scorer/pilot.py" gate --scores "$pilot"/S*/scores.csv \
  --equivalence "$pilot/s0_equivalence.json" --output "$pilot/stage1_gate_comparison.json"
```

两个起点 R_text 和 R015 至 R220 的净增益各需四项中三项超过 S0。PSNR 的 R015 至 R220 增益相对 S0 的配对源聚类区间下界需大于零，并达到 1.2 dB 或相邻档位 PSNR 严格改善比例的差值区间下界大于零。高档段以 R120 至 R220 的平均 PSNR 增益大于零判定。三个先导源的经验 bootstrap 共有 27 种等概率有序重采样，直接枚举；结果用于先导筛选。达到全部要求时选 R015 至 R220 平均 PSNR 增益最大的方案，平手按预设顺序选择。

风格冲突率使用所有同源同风格的两档组合，分母为 DINO_mix 增长的配对数，分子为其中 R03 下降的配对数。风格选择性沿用 A6 在 10 风格数据上的定义。4 风格先导缺少余下 6 个对照，原字段留空，并在 nr_r03_selectivity_pilot4 单独报告针对另 3 个风格的比较结果。

## 条件训练门禁

原码包的五种调度均未通过后，按通过的风格与画质护栏项数、两个端点 FR 改善项数之和、R015 至 R220 平均 PSNR 增益依次选定一个继续训练的调度，同分按预设顺序。该字段记为 stage2_schedule。对 T1、T2 各用 S0 和该调度渲染 60 格，逐方案执行 score.py。

```sh
/tmp/a5-nr-env/bin/python /root/a7/evaluation/stage2_gate.py \
  --stage1 /root/a7/stage1_pilot --stage2 /root/a7/stage2
```

终审对照已复现的原始 S0，并逐训练配置、源、码率核查首步诊断、字节上限和码流散列。相同调度的 R_text 必须复用同一请求、原图和生成结果。报告分别给出固定调度下的训练收益、固定训练包下的调度收益，以及各档实际 installed bpp。四个组合均未通过时停止，无全量复验结论。
