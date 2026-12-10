# Oil Painting 同码包短步数解码

在 Kodak24 四源 × 四档的 16 个 Oil Painting 码包上，对比未重训的 1 步和 8 步接收结果，以及原始 30 步接收图。1 步整组图像保留了部分主要色块与布局，但端点图肉眼可见较强颗粒噪声。8 步的四个源图均具有可辨认的构图和风格化细节。

| 步数 | 平均 PSNR / dB | 平均 SSIM | R220−R015 平均 PSNR / dB | R220−R015 平均 SSIM | 正向相邻 PSNR / SSIM |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1，修正单跃网格 | 8.225 | 0.13331 | +0.510 | −0.00269 | 12/12 · 8/12 |
| 8 | 9.861 | 0.25904 | +0.944 | +0.01334 | 11/12 · 7/12 |
| 30，历史基线 | 10.144 | 0.23972 | +1.037 | +0.01399 | 11/12 · 8/12 |

1 步使这四源的 PSNR 随档位严格递增，但平均绝对 PSNR 降 1.919 dB，平均 SSIM 降 0.10641，平均 SSIM 端点增益转为负值。8 步让平均绝对 SSIM 增 0.01932，平均绝对 PSNR 降 0.282 dB。其两项平均端点增益接近 30 步，PSNR 端点增益四源为正，SSIM 三源为正。8 步在 kodim13 上仍然出现一个 PSNR 相邻下降和三个 SSIM 相邻下降。这组样本涉及一个目标风格及四个原图，结论限于该诊断。

单步默认接收器配置的末端拉伸（`shift_terminal=0.02`）导致唯一非零时间点处除法无效，接收器以 `Nonfinite composed latent` 退出。实际单步值来自关闭末端拉伸并断言 σ 网格为 [1, 0] 的修正实验。8 步沿用默认调度。两支路都没有重训。 [失败日志](../../../work/weekly-1210-fr/download/native-control/one-step-original.log) · 单步修正（关闭末端拉伸并验证 σ=[1,0]）

核验涵盖 16 个 installed 码包及 16 个 first-use 码包的字节数和 SHA-256、每张接收图与原图的哈希，以及 1/8 步与历史同源同档接收回执中的正负提示、seed、解码内容和风格向量哈希、增益与其余采样配置。回执未直接记录码包 SHA-256，码包文件按清单核验，渲染输入按解码后的向量哈希核对。全部 48 条的接收器主体代码、模型及运行环境一致。单步包装脚本与 σ 落盘回执另行核对。PSNR 和 SSIM 在 8-bit RGB 上相对源图计算，SSIM 使用 Gaussian 权重及总体协方差。

[端点图像](endpoint-comparison.jpg) · [逐图指标](metrics.csv) · [同码包差值](paired_deltas.csv) · [逐源端点](source_endpoints.csv) · [汇总](summary.csv) · [核验回执](receipt.json) · [复算脚本](../../../work/weekly-1210-fr/receiver/analyze_steps.py)


## 冻结模型补评

对 1、8 步共 32 张图运行冻结评测后，按图像与参考 SHA-256 匹配另一次相同评测配置重算的原始 30 步同包 16 张图。每档平均覆盖四源 × 四码率。

| 步数 | Oil Painting R03 ↑ | CSD Top-1 ↑ | LPIPS ↓ | DINO mix ↑ |
| ---: | ---: | ---: | ---: | ---: |
| 1，修正单跃网格 | 0.64255 | 0/16 | 0.80536 | 0.07154 |
| 8 | 0.84493 | 16/16 | 0.75230 | 0.63509 |
| 30，历史基线 | 0.81300 | 14/16 | 0.74333 | 0.64381 |

8 步的两项风格匹配分和 SSIM 在这个小样本中高于 30 步，PSNR、LPIPS 和 DINO mix 则偏弱。1 步的 PSNR 码率单调性与较差的语义相似度、风格匹配同时出现。冻结模型结果描述指标表现，未做真人偏好验证。

[逐图同包对照](frozen_comparison_per_image.csv) · [补评汇总](frozen_comparison_summary.csv) · [短步数冻结同包评分](frozen_comparison_per_image.csv) · [短步数回执](official_nr_receipt.json) · [历史冻结评分回执](../../../work/weekly-1210-fr/scores/native-factorial/official_nr_receipt.json) · [对照脚本](../../../work/weekly-1210-fr/receiver/compare_step_backend.py)

