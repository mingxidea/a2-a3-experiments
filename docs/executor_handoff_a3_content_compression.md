# 执行任务交接单：A3 · 基于 VAA Stage 2 的单图内容向量压缩与风格化传输

> **文档用途**：本文件由规划/审阅方编写，直接面向**执行 AI** 下达落地指令。  
> **目标项目根目录**：`E:\SJTU\2026.9-2027.1\风格建模`（下文相对路径均以此为准）。  
> **核心战略转向**：不再依赖“22 风格/528 图分摊 bpp”来降低码率，而是回归上游 `microsoft/VisionAsAdaptations`（VAA / *Compression as Adaptation*）的原生压缩思路，通过**压缩单张照片的内容向量**，让**单图单风格传输本身**的真实 bpp 从 `0.675 bpp` 下探至 **`0.03–0.20 bpp`**，在同等极低码率下与 VVC（VTM 4:4:4）及 CompressAI 正面对决，并验证“码率下降的同时风格符合度（CSD）是否保持甚至提升”的 Rate–Content–Style 权衡。

---

## 1. 上游复用与外部开源引用原则（最高优先级）

1. **优先复用上游 VAA 已有实现（严禁重复造轮子）**：
   - 先检索本地已归档的上游代码（如 `deliverables/B1/cloud-storage/vaa-r5/`）以及官方仓库 `https://github.com/microsoft/VisionAsAdaptations`（特别是 `train/` 中的 Stage 2 率失真训练、`image/` 中的 UniLoRA 映射、以及其中的可学习量化 scale、均匀噪声模拟取整、熵模型与真实熵编码封装）。
   - 若上游 VAA 仓库已有可直接复用的熵模型（factorized / Gaussian / Laplace）或量化模块，**直接移植并记录对应上游 commit hash 与源文件路径**。
2. **允许在 GitHub 查找并复用成熟开源组件**：
   - 熵编码后端优先使用现成成熟库：**`compressai.ans`（已装在环境中）**、**`torchac`**、**`constriction`** 或 **`zstandard`**，严禁从零手写容易出 bug 的纯 Python 算术编码器。
   - 若涉及低比特量化或轻量感知评估，允许复用 `pyiqa`、`lpips`、`open_clip` / `timm`（DINOv2）等成熟开源实现，并在交付清单中注明来源仓库与版本。
3. **只读保护 A2 与 Track A 现有资产**：
   - 严禁覆盖 `results/A2/`、`results/A2-codec-demo/` 与现有风格库；所有 A3 实验产物独立输出至 `results/A3/`（或对应工作盘独立目录）。

---

## 2. 实验范围与分阶段推进策略

为控制 GPU 算力开销并快速验证假设，严格按 **3 个递进阶段**执行，每完成一个阶段即落盘中间结果与汇总表：

### Phase 0 · 零重训冗余摸底（PTQ + 无损熵编码，预计 < 15 分钟）
- **目的**：不重新拟合任何内容向量，直接读取 A2 已有的 24 份 `32,768` 维内容向量（优先在精选 3 图 `kodim03`、`kodim13`、`kodim23` × 4 风格 `Pixel`、`Origami`、`Fabric`、`Paper Cutting` 上跑通生成与评测，全量 24 份内容向量可一次性测压缩率）。
- **操作**：
  1. 对现有内容向量测试均匀对称量化：`Q8`（A2 基线）、`Q6`、`Q5`、`Q4`、`Q3`。
  2. 对量化后的整数序列做**真实熵编码**（使用 `compressai.ans` / `zstd` / `torchac` 落盘真实 `.bin`），对比“定长 Q8（0.675 bpp）”与“低比特量化 + 熵编码”的真实单图 bpp。
  3. 保持 A2 接收端 240 层融合与 seed=42、30 步、CFG=4 采样参数完全不变，验证量化失真从几 bit 开始影响 CSD、LIQE、Q-ReAlign 与语义内容保真度。

### Phase 1 · 风格化内容维度扫描（缩减内容向量维度 $k$）
- **目的**：验证“风格迁移不需要像原图重建那样保留全部高频细节”的假设，寻找内容向量维度甜点。
- **操作**（先在 3 图 `kodim03/13/23` × 4 风格 = 12 组上执行）：
  1. 沿用 `style_condition/phase2_codec.py` 的 Stage 1 拟合配置（200 步，lr=0.015，wd=$10^{-4}$，rank 1），仅将内容向量维度 $k$ 扫描为：**`4,096`、`8,192`、`16,384`**（对照 A2 原版 `32,768`）。
  2. 每个维度同样配合 Q8/Q6/Q4 + 真实熵编码落盘 `.bin` 并记录单图真实 bpp。
  3. 记录各维度下“单图单风格 bpp（含预装风格 6 B 请求，并单独列首次含 4,455 B 风格包口径）”与各项画质/内容/风格指标。

### Phase 2 · 接入 VAA Stage 2（率失真优化 RD + 真实熵编码）——核心创新点
- **目的**：完整复用上游 `microsoft/VisionAsAdaptations` 的两阶段范式，通过调节码率权重 $\lambda$ 扫出一条真正的**单图单风格 Rate-Quality 曲线（目标覆盖 `0.03–0.20 bpp`）**。
- **技术路线**（严格对齐上游 VAA 论文与仓库代码）：
  1. **输入初值**：以 Stage 1 拟合得到的内容向量 $\theta_c$（优先基于 Phase 1 选出的最优维度 $k^*$，同时保留一组 `k=32,768` 对照）作为 Stage 2 初始化。
  2. **量化感知训练（QAT）**：引入可学习量化步长/缩放因子 $s$，训练期采用加性均匀噪声 $\tilde{y} = \theta_c / s + \mathcal{U}(-0.5, 0.5)$，推理/编码期严格执行 $\hat{y} = \operatorname{round}(\theta_c / s)$、解码期 $\hat{\theta}_c = \hat{y} \cdot s$。
  3. **率失真联合损失**：
     $$\mathcal{L}_{\text{RD}} = \mathcal{L}_{\text{vel}}(\hat{\theta}_c) + \lambda \cdot \frac{R(\hat{y})}{H \times W}$$
     其中 $R(\hat{y})$ 使用上游 VAA 或 `compressai.entropy_models.EntropyBottleneck`（或可学习高斯/拉普拉斯概率模型）估计每维比特数。
  4. **扫描 $\lambda$ 档位**：至少选取 **4 个 $\lambda$ 档位**，使单图内容包实测码率分别落在 **`~0.03 bpp`、`~0.06 bpp`、`~0.12 bpp`、`~0.25 bpp`** 附近。
  5. **真实熵编码闭环**：Stage 2 训练结束后，必须将整数序列 $\hat{y}$、量化参数 $s$、概率表/CDF 元数据、英文内容描述和校验头打包为真实 `.bin` 文件，并在接收端执行**真实解码**恢复 $\hat{\theta}_c$ 再送入 240 层适配与采样（严禁跳过解码直接用浮点张量出图）。

---

## 3. 硬性工程约束（Review 必查项）

1. **真实码流与真实解码闭环（严禁理论熵造假）**：
   - 所有报告的 `bpp` 必须严格按实际落盘的应用层 `.bin` 总字节数计算：$\text{bpp} = \frac{\text{total\_bytes} \times 8}{H \times W}$。
   - **重要**：熵编码所需的概率模型参数（例如直方图/均值方差/量化 scale $s$）以及内容描述文本、元数据头**必须全部计入 `.bin` 字节数**；严禁用训练期估算的理论熵（`likelihoods`）替代真实码流大小。
   - 接收端必须从 `.bin` 反序列化并熵解码出 $\hat{\theta}_c$，验证重建向量与编码端 `dequantize(round(theta/s))` 逐元素一致（误差 = 0）。
2. **两种传输口径清晰分列，彻底去摊销化**：
   - 主口径（`single_installed`）：**单图内容包（含熵编码头与文本）+ 6 B 风格编号请求**（不除以 22，不做多风格分摊）。
   - 辅口径（`single_first_use`）：上述字节 + **4,455 B 风格包**（双向量首次同传口径）。
3. **NR-IQA 进程隔离与零污染**：
   - 继续沿用 `liqe`、`qualiclip`、`qrealign` **三个独立 Python 子进程** + SHA-256 增量 JSON 缓存，避免同名 `clip` 包冲突。
4. **控制变量与可复现性**：
   - 接收端采样参数严格锁定与 A2 一致：seed=42、30 步、归档 0.65 预测混合系数、CFG=4、内容与风格增益均为 1、沿用相同 22 类风格文本与冻结风格向量库。

---

## 4. 评测指标体系（新增语义内容保真度）

A3 在压低内容向量码率时，必须同时监控**“码率下降后，主体内容有没有丢、风格有没有变好/变差、画质有没有崩”**四个维度：

| 维度 | 必测指标 | 参考基准 | 说明 |
|---|---|---|---|
| **单图码率** | `content_bytes`, `total_bytes`, `bpp_single_installed`, `bpp_single_first_use` | 无 | 真实 `.bin` 文件字节数 |
| **语义内容保真（新增必测）** | **DINOv2 余弦相似度** 或 **CLIP-I 余弦相似度** | Kodak 原照 | 弥补 PSNR 对风格化图失效的短板，直接衡量“压缩内容向量后主体语义是否还在” |
| **感知与像素参考（FR）** | **LPIPS**（及可选 DISTS）、PSNR、SSIM | Kodak 原照 | 对齐上游 VAA 论文规范 |
| **风格符合度** | 冻结 **CSD 风格相似度** & **Top-1 目标风格名次** | 22 个冻结 CSD 中心 | 检验“压缩内容高频后是否反而提升风格表达” |
| **无参考画质（NR）** | **LIQE** (1–5)、**QualiCLIP** (0–1)、**Q-ReAlign-Mini-0.8B** (0–1) | 无 | 独立三进程运行，直接加载官方预训练权重 |

---

## 5. 产物目录与 Review 验收交付包

所有输出统一写入 `results/A3/`，并向规划/审阅方提交以下验收证据：

1. **上游复用与依赖溯源表（`results/A3/provenance.md`）**：
   - 明确列出复用了上游 `microsoft/VisionAsAdaptations` 的哪些文件/commit，以及选用了哪个开源熵编码后端与版本。
2. **三阶段汇总表与逐点明细**：
   - `results/A3/phase0_ptq_summary.csv`（Q8/Q6/Q5/Q4/Q3 + 熵编码对比）
   - `results/A3/phase1_dim_scan_summary.csv`（$k \in \{4096, 8192, 16384, 32768\}$ 对比）
   - `results/A3/phase2_rd_curve.csv`（VAA Stage 2 不同 $\lambda$ 下的单图真实 `bpp`、DINOv2/CLIP-I、LPIPS、CSD Top-1、LIQE、QualiCLIP、Q-ReAlign）
3. **关键核验日志（`results/A3/verification.log`）**：
   - 证明每个 `.bin` 均可独立反序列化与熵解码，解码后 $\hat{\theta}_c$ 误差为 0；
   - 证明 `bpp == total_bytes * 8 / 393216` 精确成立；
   - 证明 `liqe` / `qualiclip` / `qrealign` 在 3 个不同 PID 下完成且无 NaN。
4. **核心对比结论与可视化图（`results/A3/report.md`）**：
   - 绘制 **A3 单图单风格 Rate-Quality 曲线**，与已有 Track A 的 **VTM 4:4:4** 和 **CompressAI（`mbt2018` / `cheng2020-anchor`）** 在 `0.03–0.30 bpp` 区间画在同一张图上；
   - 给出 `kodim23` 与 `kodim13` 在 `~0.05 bpp`、`~0.12 bpp`、原版 A2 (`0.675 bpp`) 下的并排视觉对比图与简要观察结论。
