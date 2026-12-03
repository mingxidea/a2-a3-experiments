# Kodak24 A3R3 reproduction

Keep the prior Kodak24 A2 receiver, review and entropy modules, and the verified new-ten artifacts available. This runner writes all new packets and images under its own script directory.

| Variable | Input |
|---|---|
| A3_NEW10_ROOT | Prior new10-pipeline directory, including render_new10.py and header-ablation/{fit,r020} |
| A3_RD_ROOT | Prior rd-k32768 directory containing codec.py and fit.py |
| A3_REVIEW_ROOT | Prior A3 review directory with experiment.py and upstream/entropy_models.py |
| VAA_CODE_ROOT | Existing A2 receiver/runtime workspace whose input/sources has the canonical 24 Kodak PNGs |
| A3_SOURCE_ROOT | Optional exact PNG override |
| A3_STAGE1_CONTENT_ROOT | Optional exact Q8 VUP override. Defaults to received A2 content assets |

The 24 PNG and 24 VUP hashes are in input-sha256.json. Step 1 validates their contents, six portrait and eighteen landscape dimensions, and the Q8 UniLoRA settings.

~~~sh
python kodak24.py --mode preflight
python -u kodak24.py --stage all
~~~

Stage 1A runs R020, R055 and R120, then confirms all 720 receiver receipts before Stage 1B runs R160. Separate jobs can invoke --stage 1a then --stage 1b. Repeat the same command after interruption. Completed fitting directories are verified and skipped. Completed render receipts and the frozen receiver replay ZIP must stay on the worker for resume. For a local smoke with selected sources, use a separate output directory to keep its stage plan isolated.

The paused-phase commands --mode fit, --mode prepare and --mode render can run independently. Invoke --mode collect alongside rendering to refresh incremental stage-1a/rows.json or stage-1b/rows.json after PNG, replay ZIP and JSON receipts arrive. Stage manifests are written atomically and remain immutable once prepared. Transfer incremental records and matching out and streams files together. Full image payloads and replay ZIPs may require separate storage.

All four targets use true installed-byte ceilings including the separate content envelope and style request. The fitting seed comes from the exact canonical Q8 vector. The fixed receiver uses native CFG 4, sigma 1, 30 steps, seed 42 and unit content and style gains. Only the 30 A3R3 R020 images from kodim03, kodim13 and kodim23 and their three training packets are reused. Image receipts and installed packets must match the previous SHA-256, and each reused content frame independently decodes against the preserved reference vector.

---

## 历史资产定位

当前分支已直接包含本轮渲染产物、常规重采样编码结果，以及上轮三源 75 个重采样点。其余历史资产存放于 [历史实验分卷（a2-a3-20261202）](https://github.com/mingxidea/a2-a3-experiments/releases/tag/a2-a3-20261202)：
- `a2a3-001.zip`、`a2a3-002.zip`：209 个原生 Track A 点的 PNG 与码流；
- `a2a3-004.zip`：A3 评分脚本所需的 24 张标准 Kodak 原照。

可查阅根目录 `FILES.csv` 按相对路径检索对应分卷与 `SHA-256`，并将其还原至表内指定的仓库相对路径。

---

## 回传、评分与第三方核验

- **增量回传（`transfer.py`）**：云端默认将两阶段产物写入脚本所在目录；`transfer.py` 负责按「单源 × 单码率 × 10 风格」成组拉取，齐备并校验通过后写入本地 `assets/`。主机名、端口、主机公钥 `SHA-256` 与远程路径由命令行传入，登录口令通过终端交互输入。仓库已直接提供核验完毕的数据，可直接查阅或复核。
- **本地评测与审计（仓库根目录运行）**：沿用既有 PyTorch、PyIQA 与冻结权重环境。若本机已安装 CompressAI rANS 扩展，可在 `audit_kodak24.py` 中附加 `--decode-rans` 对每条码流执行独立重解。评分前自动校验接收图与原照 `SHA-256`，各官方指标权重哈希记录于独立评分收据中：

```sh
python results/A3/kodak24-new10/evaluate24.py official
python results/A3/kodak24-new10/evaluate24.py v1
python results/A3/kodak24-new10/evaluate24.py join
python results/A3/kodak24-new10/audit_kodak24.py --require-complete --points results/A3/kodak24-new10/a3_kodak24_points.csv --allow-missing-v2
python results/A3/kodak24-new10/kodak24_summary.py --allow-missing-v2 --baseline results/A2-codec-demo/baselines-resampled-kodak24/measurements_resampled_kodak24.csv --baseline results/A2-codec-demo/baselines-resampled-kodak24/measurements_native_kodak24_under_024.csv
```

> **备注**：流水线通过 `evaluate24.py watch` 对回传图像分批打分，最终由一次完整清单调用为各官方指标生成独立进程收据。因 `FR v2` 封存测试有两项门禁未达标，正式 Kodak 表按规程留空该列，重建统计时须传入 `--allow-missing-v2` 明确保留此状态。
