# A5 内容与风格评分复跑

正式推理使用 Linux、Python 3.12、PyTorch 2.8.0+cu128、torchvision 0.23.0、transformers 4.37.2、Pillow 12.1.1、pyiqa 0.1.13、timm 1.0.31。完整图与 A4 的容差为 2e-5。当前算力镜像预装的 transformers 5.2.0 在本项目上无法通过该对照。冻结 PNG、模型与辅助脚本的字节摘要由入口检查。

## 运行位置与资产

SSH 实例的正式目录是 `/root/cloud-storage/A5-20261208/results/A5/decoupled-eval`。在此目录运行下列命令。模型、Kodak 图片与两个官方画质权重均在持久卷；`/tmp/a5-nr-env` 是本次使用的临时解释器，实例重启后可按以下命令重建。

```bash
/root/miniconda3/envs/app/bin/python -m venv --system-site-packages /tmp/a5-nr-env
/tmp/a5-nr-env/bin/python -m pip install 'numpy==2.2.6' 'Pillow==12.1.1' 'transformers==4.37.2' 'pyiqa==0.1.13' 'timm==1.0.31'
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
cd /root/cloud-storage/A5-20261208/results/A5/decoupled-eval
```

`cloud_paths.json` 列出 A4 基础源码目录、后续冻结记录、历史评测脚本与权重。独立 Linux 工作区可复制此配置并改路径。DINO 权重目录需要 config.json、preprocessor_config.json 和 model.safetensors。官方画质的 liqe_weights 目录需要 liqe_koniq.pt 和 ViT-B-32.pt。R03 必须使用冻结记录 nr 条目指定的权重和官方 KonIQ 骨干。为了复用历史裁切函数，crop 指向 Git 提交 2e274bf 的 fr-r02/fr_target_crop.py，fr_kodak.py、fr_pairs.py 和 style-topiq-r01-training/topiq_kodak24_summary.py 须可导入。校验按原始 Git 字节（LF）进行。实例已有冻结辅助文件。

## 独立评分与检查

```bash
/tmp/a5-nr-env/bin/python -B predict_decoupled_a5.py --input images.csv --asset-root /path/to/images --output scores.csv --config cloud_paths.json
/tmp/a5-nr-env/bin/python -B smoke_decoupled.py --output-dir ./smoke-replay
/tmp/a5-nr-env/bin/python -B smoke_decoupled.py --with-official-quality --output-dir ./quality-replay
/tmp/a5-nr-env/bin/python -B run_kodak_conditions.py --device cuda --batch-size 12 --output /path/to/new-results
/tmp/a5-nr-env/bin/python -B replay_r02_conditions.py --device cuda --batch-size 4 --output /path/to/new-results
```

两个 Kodak 入口都读取 1,920 图的冻结 A4 主表。DINO 运行读取四组配对标签及原始 spatial 表。R02 前向使用与历史评分相同的批大小 4、连续参考批张量、开启 cuDNN TF32 卷积并关闭 CUDA 矩阵乘法 TF32。A5 的 DINO 与 R03 禁用两种 TF32 路径。八张冒烟样本覆盖八个码率与八个来源，所有十个风格输出及内容分均逐图对照。官方质量开关在独立 CPU 子进程评分，并留下两个 PID 和缓存摘要。

统计脚本仅需 Python 与 NumPy，既可在 Windows 上运行也可在 Linux 上运行。先将两项重放输出放入同一输出目录，并准备 Git 提交 2e274bf 的 results/A4、results-fr-r02 两个目录。

```bash
python summarize_conditions.py --archive /path/to/frozen-repository --output /path/to/new-results
```

输出包括八档同口径对照、按源配对重抽的 95% 区间、旧四档重放回查。原始 R02 旧四档 crop CSV 只记录十个联合画像输出；本次重放同时输出内容头。
