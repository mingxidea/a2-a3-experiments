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

## 查找历史资产

本分支提供本轮渲染和常规编码生成的图像、码流，以及上一轮三个源的 75 个重采样点。209 个原生 Track A 点的 PNG 和码流在先前发布的 `a2a3-001.zip`、`a2a3-002.zip`，A3 评分脚本使用的 24 张 Kodak 原照在 `a2a3-004.zip`。仓库根目录的 `FILES.csv` 可逐路径查询分卷及 SHA-256。将所需成员还原为表中所列的仓库相对路径。[历史实验分卷](https://github.com/mingxidea/a2-a3-experiments/releases/tag/a2-a3-20261202)

## 回传、评分和第三方核验

云端默认将两阶段的输出写到生成脚本所在目录。回传程序 `transfer.py` 从该目录下载数据，一个源、一个码率的十张图齐备后再校验并写入本地 `assets/`。主机名、端口、主机公钥 SHA-256 和远程目录通过参数传入，登录口令在终端提示时输入。发布包已包含核验后的数据，可直接浏览或重新核验。

从仓库根目录执行。官方指标沿用历史 PyTorch、PyIQA 和冻结权重环境。运行 `audit_kodak24.py` 时若环境提供 CompressAI rANS 扩展，可追加 `--decode-rans` 对每个码流独立重解。本地评分前核对接收图、参考原照的 SHA-256；各官方指标的权重 SHA-256 记在独立的评分收据中。

~~~sh
python results/A3/kodak24-new10/evaluate24.py official
python results/A3/kodak24-new10/evaluate24.py v1
python results/A3/kodak24-new10/evaluate24.py join
python results/A3/kodak24-new10/audit_kodak24.py --require-complete --points results/A3/kodak24-new10/a3_kodak24_points.csv --allow-missing-v2
python results/A3/kodak24-new10/kodak24_summary.py --allow-missing-v2 --baseline results/A2-codec-demo/baselines-resampled-kodak24/measurements_resampled_kodak24.csv --baseline results/A2-codec-demo/baselines-resampled-kodak24/measurements_native_kodak24_under_024.csv
~~~

流水线使用 `evaluate24.py watch` 对持续回传的图像分批评分；最终一次调用为同一完整清单生成各官方指标的独立进程收据。FR v2 封存测试有两项未达发布门槛，正式 Kodak 表保留空值。重建统计时用 `--allow-missing-v2` 明确保留这一状态。
