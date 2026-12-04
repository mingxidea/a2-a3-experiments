# 风格偏好 TOPIQ 训练包

项目代码以 mingxidea/a2-a3-experiments 的 8996816a23c95a3c0af8db90f122f9b0b1f2364d 为准。这个独立目录包含训练、开发集对照、真人校准标签重建版和数据核验结果。历史模型与官方权重由项目工作副本提供。运行命令时，工作目录为解压后的训练包目录。

## 从已联网的本机启动

解压本包，在目录中运行下面的命令，把示例主机和端口换成租用实例的实际值。SSH 客户端在本机处理认证，脚本不会记录密码。

```bash
bash launch_from_local.sh user@host 22
```

启动器会将包上传到远端用户目录的独立子目录，在后台执行 start_server.sh，并打印目录名、日志查看命令和退出码查看命令。launch.pid 只表明远端脚本已发起；检查 launch.log 和具体 run 的产物可判断是否进入训练。在可直连服务器的执行环境里，也可以进入已上传目录直接启动。自动化实验的分支与顺序以 start_server.sh 为准，后面的命令用于单独复查。

## 评分口径

以视觉大模型十个画像的评分为主要监督。根据 R01 既有校准记录，在指定十种作者画风的 train/dev 范围，对 Oil_Painting 画像减 0.25 分，最低为 1。共 852 张符合条件，655 个训练值和 179 个开发值发生变化。原始 CSV 为 2,605 行、22 个画像，训练取其中十列。此次用固定 Git 原始表重新应用已记录规则，文件摘要与历史派生文件不同。详情见 data/r01_provenance.json；当前表已通过逐 ID、逐字段、十进制和按源划分校验。原始真人答卷未打包。

## 环境与素材

使用 Python 3.11+，在服务器已有的项目环境中核对 PyTorch、torchvision、timm、pyiqa、numpy、scipy 和 Pillow。GPU 冒烟测试前记录实际安装版本与 CUDA 环境。上游 CFANet 可对照 chaofengc/IQA-PyTorch 提交 a1ea1472e500e78014d69d08efbfd256deaa7cd1 的 pyiqa/archs/topiq_arch.py。仓库历史脚本也支持归档的 vendor 路径，应记录真正加载的文件。两个官方基座放在项目根目录下 work/topiq/weights/ 中，使用项目 style_topiq_frozen.json 的完整 SHA-256 校验：

- cfanet_nr_koniq_res50-9a73138b.pth
- cfanet_fr_kadid_res50-2c4cc61d.pth

复现冻结基线还需在 results/A3/new10-pipeline 中还原真正的 style_topiq_nr.pt 和 style_topiq_fr.pt。Git LFS 指针需要先取回原文件。训练、开发原图及参考图共 3,916 个路径，索引字节数合计约 5.57 GiB。

```bash
# 将路径指向服务器上的实际项目和输出父目录
repo=/path/to/a2-a3-experiments
runs=/path/to/new-experiment
ratings="$PWD/data/ratings_derived_reconstructed.csv"
mkdir -p "$runs"
python topiq_data.py --repo "$repo" --ratings "$ratings"
# 已有完整图像时可在下条命令末尾加 --verify-only
python "$repo/results/style-modeling-data/dataset/restore_omni.py" --asset-root "$repo" --split train --split dev
```

## 实验顺序

以下是 bash 示例，各次运行用独立输出目录。先用一个真实图像批次核对反向传播、参数变化和 BN 状态。NR 用同一批标签和 split 比较冻结 v1、只训练后段注意力、解冻 layer4、解冻 layer3+4。三个可训练分支用相同图像尺寸、epoch、batch 和随机种子，按开发集十画像宏 SRCC 选轮次。可用多个固定种子复核领先分支。此处 12 轮、batch 8 和两个学习率是建议起点。

```bash
common=(--repo "$repo" --ratings "$ratings" --batch-size 8 --device cuda)
python topiq_train.py "${common[@]}" --mode nr --variant layer4 --smoke-only --output "$runs/nr-smoke"
python topiq_train.py "${common[@]}" --mode fr --variant layer4 --smoke-only --output "$runs/fr-smoke"
for mode in nr fr; do
  python topiq_train.py "${common[@]}" --mode "$mode" --variant frozen-v1 --output "$runs/$mode-v1"
done
for variant in post-attention layer4 layer3+4; do
  python topiq_train.py "${common[@]}" --mode nr --variant "$variant" --epochs 12 --output "$runs/nr-$variant"
  python topiq_evaluate.py --repo "$repo" --ratings "$ratings" --baseline "$runs/nr-v1/dev_predictions.csv" --candidate "$runs/nr-$variant/dev_predictions.csv" --output "$runs/nr-$variant/comparison.json"
done
```

FR 的第一组对照固定十维偏好目标，在同一初始化下比较 head-only、post-attention 和 layer4，并分别对比 official（KADID）与 transfer-nr（KonIQ 迁移）初始化。示例给出其中一个组合。错配参考只用于诊断；纯风格标签在换参考后保持相同，不用“换参考必降分”选纯风格模型。

```bash
python topiq_train.py "${common[@]}" --mode fr --variant post-attention --init transfer-nr --epochs 12 --output "$runs/fr-transfer-attention"
python topiq_evaluate.py --repo "$repo" --ratings "$ratings" --baseline "$runs/fr-v1/dev_predictions.csv" --candidate "$runs/fr-transfer-attention/dev_predictions.csv" --reference-mismatch --output "$runs/fr-transfer-attention/comparison.json"
```

## 读结果

训练输出包括最优检查点、开发集逐图预测和每画像 SRCC、PLCC、RMSE。比较脚本对同一批开发图的候选与历史 v1 做配对比较，以 267 个来源组重采样估计宏 SRCC 差值的区间。单独检查油画画像的 RMSE 和排序变化；其余九列的提升反映模型适配。开发集用来选模，区间仅描述这批数据。最终与真人偏好的一致性应在独立的同源同风格候选盲评上验证。分数与 DINOv2 的一致性可检验对内容代理标签的拟合；真人对内容与风格的取舍需要独立评价。

## 拆开验证 FR 的目标

冻结 NR 对每张目标图给十个画像的纯风格分；归档的冻结 DINOv2 给正确、受扰动和错配参考图各一个内容分。下面的开发集对照输出两类分量，可同时导出旧的固定几何组合。它是后续训练 FR 的对照组。DINOv2 本身参与构造内容代理标签，因此相关诊断不能当成人工内容评测。

```bash
python topiq_fr_content.py --repo "$repo" --ratings "$ratings" --nr-predictions "$runs/nr-v1/dev_predictions.csv" --output "$runs/fr-component-dev.json" --scores-csv "$runs/fr-component-dev.csv" --include-joint
```

data/dev_label_diagnostics.json 已使用真实的 429 条开发样本和对应归档内容分计算。正确配对的纯风格标签与旧联合标签的十画像平均 SRCC 为 0.6443。此数值衡量两种监督目标之间的差别。

## 给新生成图打分

新候选以训练过程写出的 best.pt 为输入，同目录保留 dev_report.json 以核对模型文件。清单包含 image，可选 id 和 style；FR 还需要对应内容原图的 reference。所有图像路径均相对 asset-root。输出包含十个画像分数，填写 style 后还包括目标分和该画像在同一张图上的排名。示例将训练包部署在服务器上后执行：

```bash
python topiq_predict.py --repo "$repo" --checkpoint "$runs/nr-layer4/best.pt" --asset-root /path/to/images --input new-images.csv --output new-nr-scores.csv
```
