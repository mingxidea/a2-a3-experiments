# 开发集配对比较核验

比较器在同一批 429 张开发图上，以 ID 对齐每个模型的预测，并逐项核对 R03 清单和 R01 加权原表中的 4,290 个画像真值。采用原评估程序按 267 个来源组配对重采样 2,000 次，随机种子为 20261120。下表为十画像宏平均的差值，括号内为 95% 百分位区间，RMSE 越低越好。[比较脚本](compare_runs.py)

| 实测 R01 对照 | Δ SRCC | Δ PLCC | Δ RMSE |
| --- | ---: | ---: | ---: |
| NR b8 减 b4 | +0.01188（+0.00656 至 +0.01755） | +0.01444（+0.00973 至 +0.01926） | −0.01540（−0.01782 至 −0.01298） |
| FR b8 减 b4 | −0.00145（−0.00691 至 +0.00375） | +0.00848（+0.00392 至 +0.01298） | −0.01156（−0.01373 至 −0.00933） |

在这两组历史配置中，b4 的训练预算是 12 轮，b8 是 24 轮。NR 的差值包含批大小和训练预算的共同影响。另与冻结 v1 比较后，NR 和 FR 两组各 33 项宏平均与逐画像差值，以及对应区间端点，均与已发布结果相差小于 1e−13。[NR 核验结果](paired_legacy_nr.json) · [FR 核验结果](paired_legacy_fr.json) · [NR 历史区间](../../../results-r01/nr-refinement-intervals.json) · [FR 历史区间](../../../results-r01/fr-refinement-intervals.json)

运行环境需要 NumPy 与 SciPy。从仓库根目录运行下列命令即可复现 FR 核验。R03 使用相同的预测列，比较多个训练种子时对同一组配置重复传入 `--candidate 同一组名 各自运行目录`。输出分别记录每个种子的配对区间、种子间均值与样本标准差，以及按来源组计算的种子均值差区间。上述历史配置各只有一个训练种子，种子间标准差记为 `null`。混用模型模式、重复种子、开发 ID 重复、真值变化四项错误输入均已验证会被拒绝。

```sh
python3 results/A4/phase1-topiq-r03/compare_runs.py --mode fr \
  --candidate R01-b8 results-r01/fr-transfer-nr-post-attention-b8-e24 \
  --baseline R01-b4 results-r01/fr-transfer-nr-post-attention \
  --baseline frozen-v1 results-r01/fr-v1 \
  --output results/A4/phase1-topiq-r03/paired_legacy_fr.json
```
