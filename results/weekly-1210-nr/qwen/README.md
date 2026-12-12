# Qwen 独立视觉推理与历史档案复核

本目录包含公开 Qwen3-VL 的本地逐图原始答卷、模型与提示凭据，以及历史视觉 API 的同图核验。Qwen 的十项联合提示测画风相似度，单画像提示测采用指定口味时的模拟偏好，GPT 历史标签供对照。真人评分来自独立回收的历史或本轮问卷。

## 可复跑入口

模型使用官方 `Qwen/Qwen3-VL-2B-Instruct` revision `89644892e4d85e24eaac8bacfd4f463576704203`，权重 `model.safetensors` 为 4,255,140,312 字节，SHA-256 为 `7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0`。模型目录还需要同 revision 的 tokenizer、视觉预处理和聊天模板配置。[官方权重](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203)

以下命令从项目根运行。项目 `runtime.json` 提供 Python 入口。推理使用现有 `work/kodak-nr/qrealign/packages` 内 Transformers 实现，权重单独从官方缓存目录加载。脚本开启离线模式，图像路径和元数据仅用于本地找图和核验，模型输入只有图像像素及固定提示。

```powershell
$py = (Get-Content runtime.json | ConvertFrom-Json).python
$qwen = 'results/weekly-1210-nr/qwen'
& $py -B "$qwen/audit_historical.py"
& $py -B "$qwen/run_official.py" --device cuda
& $py -B "$qwen/run_official.py" --device cuda --panel kodak
& $py -B "$qwen/compare_official.py"
& $py -B "$qwen/persona_score.py" infer
& $py -B "$qwen/persona_score.py" compare
& $py -B "$qwen/persona_score.py" infer --human-dev
& $py -B "$qwen/direct_2afc.py" infer
& $py -B "$qwen/direct_2afc.py" analyze
```

推理入口可通过 `--model` 指向其他位置的同版缓存。主提示输出每图十个整数；对事前按固定 SHA 顺序锁定的前 24 张重跑逆序提示。冻结 Kodak 60 对按候选图 SHA 去重，输出单图十项分，再在每道题上选取目标画像列。单画像入口只提取相应文稿的第一人称口味段落，每图每画像一次，按同键复用结果。输出记录为 JSONL，解析失败使用空值并保留原文。统计脚本只使用共同可解析样本。

## 结果

Omni 主提示的 333 张图、10 个画像全部成功解析。对历史 GPT 模拟画像标签，官方 Qwen、通用 TOPIQ-NR、Style-TOPIQ-NR R03 的宏 SRCC 分别为 0.405、0.241、0.887，宏 KRCC 分别为 0.340、0.171、0.759。按 256 个源组配对重采样，Qwen 减通用 NR 的宏 SRCC 差为 +0.164，95% 区间 [0.116, 0.211]。R03 减 Qwen 为 +0.482，[0.447, 0.518]。R03 与 Qwen 的同图宏 SRCC 为 0.402。

24 张图仅翻转选项顺序后，240 个同图同画像评分的平均绝对差为 2.713 分（满分 10），31.25% 完全一致。联合提示适合作为独立画风判断的探索对照。其强顺序效应限制了把单次分数作为稳定画像偏好标尺的解释。

冻结 Kodak 60 对的 120 张候选 PNG 全部核验并完成联合提示。目标画像分有 50 对同分。其余 10 对中，6 对由高码率图胜出，4 对由低码率图胜出，3 对与 R03 的选择方向一致。此处记录模型的选择，未使用真人答卷。

Omni 40 主对的单画像模型评分覆盖 80 个同图目标键。36 道历史 GPT 标签有明确方向的题中，联合 Qwen 为 21 同向、5 反向、10 平分，单画像 Qwen 为 3 同向、1 反向、32 平分，R03 为 32 同向、4 反向、0 平分。另有 4 道 GPT 标签平分。单画像 Qwen 有 70/80 个分数为 7。补充历史真人开发面板的 40 个图与目标键均完成模型推理。

直接 A/B 任务沿用单画像口味，移除整数评分环节。同一道题分别保持原顺序和交换位置，固定只接受单个 A 或 B。两次均有效且选择同一实体的题才与 R03、Kodak 高码率图或 Omni GPT 标签方向比较。对照方平分单列。直接 A/B 结果独立于上面的单图预测。

| 面板 | 有效 A/B 输出 | 选第一槽 | 交换后仍选同一张图 | 稳定题与 R03 同向 | 其他稳定题对照 |
| --- | ---: | ---: | ---: | ---: | --- |
| Kodak 60 对 | 120/120 | 114/120（95.0%） | 6/60（10.0%） | 2/6 | 高码率 3/6 |
| Omni 40 主对 | 80/80 | 51/80（63.8%） | 23/40（57.5%） | 19/23 | GPT 标签 18/21 |

Kodak 的原序与交换后选第一槽分别为 58/60、56/60。Omni 分别为 22/40、29/40。Omni 的 23 道稳定题中有 2 道 GPT 标签同分。强制选择提高了回答率，Kodak 仍以位置偏好为主。稳定题对照描述该子集的模型方向，未使用真人答卷。

- [历史独立视觉 API 与训练标签覆盖复核](historical-report.md)
- [Omni 333 与固定顺序对照](official-analysis-receipt.json) · [逐画像相关](official-per-style.csv) · [源组配对区间](official-macro-paired-bootstrap.csv)
- [冻结 Kodak 60 题逐题预测](official-kodak-pair-preferences.csv) · [汇总凭据](official-kodak-receipt.json)
- [40 道主对的单画像评分](official-persona-items.csv) · [逐画像同图关联及选择结果](official-persona-agreement.csv)
- [历史真人开发面板的 40 个补充模型答卷](official-human-dev40.jsonl)
- [直接 A/B 两种顺序的原始答卷](official-direct2afc.jsonl) · [逐题稳定性与方向](official-direct2afc-pairs.csv) · [分面板汇总](official-direct2afc-summary.csv)
