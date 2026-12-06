# 本轮使用的上游资产

17 个用于数据读取、模型定义和参考对照的历史项目文件逐一与固定 Git 对象比对通过。主要训练输入的 SHA-256 见[实验协议](protocol.md)。本轮使用的官方 KonIQ、KADID 文件均由完整 SHA-256 鉴定。[项目基线](https://github.com/mingxidea/a2-a3-experiments/tree/cf686308fca429bbd9e042c56f3af7f981dcfe65) · [官方 IQA 权重修订](https://huggingface.co/chaofengc/IQA-PyTorch-Weights/tree/1f172bb5a161c2d44b32785b6de9e58499c21876)

OmniConsistency 的目标图和参考图取自 `showlab/OmniConsistency` 修订 `e94c0159f71b93aa24786b737efb91a44704a4b5`。两个允许划分共 3,916 个路径、3,438 种字节内容。恢复时以项目归档的字节数和完整 SHA-256 核验每张图。[数据版本](https://huggingface.co/datasets/showlab/OmniConsistency/tree/e94c0159f71b93aa24786b737efb91a44704a4b5)

历史降质参考的 PNG 重建采用 Pillow 11.3.0 与 zlib-ng 2.2.4。Linux 服务器以 `--zlib-compat` 构建 zlib-ng，仅在生成降质图的进程中加载所得 `libz.so.1`。运行时报告 `1.3.1.zlib-ng` 和 `2.2.4`。源码提交为 `860e4cff7917d93f54f5d7f0bc1d0e8b1a3cb988`，标签源码包 SHA-256 为 `a73343c3093e5cdc50d9377997c3815b878fd110bf6511c2c7759f2afb90f5a3`，本次构建的共享库为 `f8bf7b70d7ea681b7f9baeea6a32e390220c4c1e436bbd8861902451d9091d0b`。原归档的 429 张开发降质图和 1,529 条训练降质记录均复现。zlib-ng 使用 zlib 许可证。[上游代码](https://github.com/zlib-ng/zlib-ng/tree/860e4cff7917d93f54f5d7f0bc1d0e8b1a3cb988) · [许可证](https://github.com/zlib-ng/zlib-ng/blob/2.2.4/LICENSE.md)

内容特征复用项目已有的 `facebook/dinov2-base`，模型库修订为 `c73891fc3a90e8fe9ffead361cec7058e0319f03`。权重 SHA-256 为 `d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841`，配置为 `f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70`，预处理器为 `14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828`。该固定修订的模型卡标注 CC BY-NC 4.0。[模型卡](https://huggingface.co/facebook/dinov2-base/blob/c73891fc3a90e8fe9ffead361cec7058e0319f03/README.md)
