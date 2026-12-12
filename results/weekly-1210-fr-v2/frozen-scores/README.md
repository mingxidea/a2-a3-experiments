# V2 冻结评分归档

`development/<方案>/scores.csv` 为原样归档的标准冻结评分。七组新方案各附 `scores.receipt.json`，绑定评分表及三类冻结评测进程。S0 与 Early 的表继承原开发集归档，其 SHA-256 见上级开发门控和图件回执。

`../physical-rate-audit.csv` 记录档内实测字节与 bpp 范围。路线 A 根据冻结评分与接收回执核对物理码包的哈希及字节数，路线 B 额外逐字节核验 48 个本地 A3R5 物理码包。大型渲染图由工作区保存，轻量图件及评分表通过上级 `SHA256SUMS` 封存。

有完整留出证据时，以 `seal_v2.py <同步开发目录> <物理 A3R5 码包目录> --holdout <同步留出目录>` 追加留出评分、门控和 144 行 RGB PSNR 复算。当前状态以 `../verification.log` 为准。
