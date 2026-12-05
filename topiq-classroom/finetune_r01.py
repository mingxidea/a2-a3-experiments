#!/usr/bin/env python3
"""用自己的十项风格标注训练或继续微调 Style-TOPIQ，并用保存的模型打分。

Python 3.11+，使用仓库 R01 的依赖环境（pyiqa 0.1.13）。
CSV 的图片路径相对 CSV 目录。group 是同一原图的共有编号，split 填 train 或 val。
十列分数使用原始 1–10 分。train 和 predict 的参数见各自的 --help。
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace


FORMAT = "style-topiq-classroom-v1"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="训练十项风格偏好分，并保存验证误差最低的模型")
    predict = commands.add_parser("predict", help="用 R01 或本脚本训练的模型输出十个风格分")
    for command in (train, predict):
        command.add_argument("--repo", required=True, type=Path, help="a2-a3-experiments 源码目录")
        command.add_argument("--device", default="auto", help="auto、cpu 或 cuda。auto 优先使用 CUDA")
    start = train.add_mutually_exclusive_group(required=True)
    start.add_argument("--init", choices=["official"], help="用官方完整 CFANet 初始化一个新的风格模型")
    start.add_argument("--checkpoint", type=Path, help="从这份 R01 或课堂风格权重开始微调")
    train.add_argument("--mode", choices=["nr", "fr"], help="官方初始化时必填；微调时从权重读取")
    train.add_argument("--csv", required=True, type=Path, help="含图片、分组、划分、十项风格分的 CSV")
    train.add_argument("--out", required=True, type=Path, help="新的输出 .pt 文件")
    train.add_argument("--scope", choices=["head", "attention", "layer4"], default="head",
                       help="依次开放风格头、末端注意力与池化、ResNet 第四阶段")
    train.add_argument("--lr", type=float, default=1e-5, help="头部学习率，layer4 使用它的十分之一")
    train.add_argument("--batch", type=int, default=4, help="每个训练批次的图片或图对数")
    train.add_argument("--epochs", type=int, default=5, help="遍历全部训练样本的次数")
    train.add_argument("--loss", choices=["smooth-plcc", "mse"], default="smooth-plcc")
    train.add_argument("--seed", type=int, default=20261120)
    predict.add_argument("--checkpoint", required=True, type=Path)
    predict.add_argument("--image", required=True, type=Path, help="待评图片")
    predict.add_argument("--reference", type=Path, help="FR 对应的原图")
    args = parser.parse_args()
    for name in ("repo", "csv", "out", "checkpoint", "image", "reference"):
        value = getattr(args, name, None)
        if isinstance(value, Path):
            setattr(args, name, value.expanduser())
    if args.command == "train":
        if args.init and not args.mode:
            train.error("--init official 请同时选 --mode nr 或 --mode fr")
        if args.lr <= 0 or not math.isfinite(args.lr) or min(args.batch, args.epochs) < 1:
            train.error("学习率要是有限正数，batch 和 epochs 至少为 1")
        if os.path.lexists(args.out):
            train.error(f"输出位置已存在，请换一个新文件名：{args.out}")
    return args


def load_project(repo):
    """复用项目本身的图像处理、十维头、损失函数和训练模式。"""
    train_dir = repo.resolve() / "style-topiq-r01-training"
    if not (train_dir / "topiq_train.py").is_file():
        raise ValueError("--repo 请指向含 style-topiq-r01-training 的 a2-a3-experiments 目录")
    sys.path.insert(0, str(train_dir))
    import topiq_train

    topiq_train.load_dependencies(repo.resolve())
    return topiq_train


def read_labels(path, mode, styles):
    roles = ("image", "reference") if mode == "fr" else ("image",)
    required = {"group", "split", *roles, *styles}
    rows = {"train": [], "val": []}
    seen_groups, seen_images = {}, {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not required.issubset(fields):
            raise ValueError(f"CSV 表头需唯一且含这些列：{', '.join((*roles, 'split', 'group', *styles))}")
        for row in reader:
            line = reader.line_num
            if None in row or any(row.get(field) is None for field in required):
                raise ValueError(f"CSV 第 {line} 行的列数有误")
            split = row["split"].strip()
            group = row["group"].strip()
            if split not in rows or not group:
                raise ValueError(f"第 {line} 行需要非空 group，split 必须是 train 或 val")
            if seen_groups.setdefault(group, split) != split:
                raise ValueError(f"同一原图组 {group!r} 跨越训练集和验证集")
            paths = {}
            for role in roles:
                name = row[role].strip()
                image = (path.parent / Path(name).expanduser()).resolve()
                if not name or not image.is_file():
                    raise ValueError(f"第 {line} 行的 {role} 找不到图片：{image}")
                if seen_images.setdefault(image, split) != split:
                    raise ValueError(f"同一图片出现在训练集和验证集：{image}")
                field = "target_path" if role == "image" else "reference_path"
                paths[field] = image
            try:
                scores = [float(row[style]) for style in styles]
            except ValueError as exc:
                raise ValueError(f"第 {line} 行的十个风格分须为数字") from exc
            if not all(1 <= score <= 10 for score in scores):
                raise ValueError(f"第 {line} 行的风格分须介于 1 和 10")
            rows[split].append({**paths, "scores": [(score - 1) / 9 for score in scores]})
    if not all(rows.values()):
        raise ValueError("CSV 至少需要一个训练组和另一个独立的验证组")
    return rows


def load_start(args, trainer):
    """读取一个完整的网络；从现有权重开始时直接恢复已学好的十维头。"""
    import pyiqa

    st = trainer.st
    state = None
    checkpoint = args.checkpoint
    if checkpoint is None:
        mode = args.mode
    else:
        saved = trainer.torch.load(checkpoint, map_location="cpu", weights_only=True)
        if not isinstance(saved, dict):
            raise ValueError("需要完整的 R01 或课堂十维风格权重")
        if saved.get("format") == FORMAT:
            mode, styles = saved["mode"], saved["styles"]
        elif saved.get("protocol", {}).get("schema") == 1 and "model" in saved:
            protocol = saved["protocol"]
            mode, styles = protocol["settings"]["mode"], protocol["styles"]
        elif "head" in saved and "base_sha256" in saved:
            raise ValueError("这是 R02 内容头；--checkpoint 请选配套 R01 的 best.pt")
        else:
            raise ValueError("请选择 R01 best.pt 或本脚本训练的十维风格权重")
        if mode not in {"nr", "fr"} or tuple(styles) != tuple(st.STYLES):
            raise ValueError("权重的模式或十个风格的顺序与当前项目不符")
        if getattr(args, "mode", None) not in (None, mode):
            raise ValueError(f"该权重属于 {mode.upper()} 模型，请核对 --mode")
        state = saved.get("model")
        if not isinstance(state, dict) or not state:
            raise ValueError("文件中缺少完整的 model 参数")

    options = {"backbone_pretrain": False, "pretrained": checkpoint is None}
    if checkpoint is None:
        path = st.NR_WEIGHTS if mode == "nr" else st.FR_WEIGHTS
        if path.is_file():
            if not trainer.digest(path).startswith(path.stem.rsplit("-", 1)[-1]):
                raise ValueError(f"项目中的官方权重校验失败：{path}")
            options["pretrained_model_path"] = str(path)
    model = pyiqa.create_metric(f"topiq_{mode}", device="cpu", **options).net
    model.score_linear = st.Preference(model, "mlp").head
    if state is not None:
        model.load_state_dict(state, strict=True)
    return mode, model


def open_layers(model, scope, trainer):
    """沿用 R01 解冻层的范围，冻结 BatchNorm 和上游未参与前向的自注意力。"""
    model.requires_grad_(False)
    blocks = {"head": model.score_linear}
    if scope in {"attention", "layer4"}:
        blocks.update(cross_attention=model.attn_blks, attention_pool=model.attn_pool)
    if scope == "layer4":
        blocks["layer4"] = model.semantic_model.layer4
    for block in blocks.values():
        block.requires_grad_(True)
    for decoder in model.attn_blks:
        for layer in decoder.layers:
            layer.self_attn.requires_grad_(False)
    for module in model.modules():
        if isinstance(module, trainer.nn.modules.batchnorm._BatchNorm):
            module.requires_grad_(False)
    return blocks


def train(args, trainer, mode, model, device):
    torch, st = trainer.torch, trainer.st
    rows = read_labels(args.csv, mode, st.STYLES)

    def loader(split):
        images = trainer.Images(rows[split], args.csv.parent, mode)
        return torch.utils.data.DataLoader(images, batch_size=args.batch, shuffle=split == "train")

    training, validation = loader("train"), loader("val")
    blocks = open_layers(model, args.scope, trainer)
    rates = SimpleNamespace(head_lr=args.lr, backbone_lr=args.lr / 10)
    optimizer = trainer.build_optimizer(model, blocks, rates)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(training))
    trainable = [param for param in model.parameters() if param.requires_grad]

    def predict(*images):
        return model.forward_cross_attention(*images).sigmoid()

    settings = {
        "scope": args.scope, "lr": args.lr, "batch": args.batch, "epochs": args.epochs,
        "loss": args.loss, "seed": args.seed, "csv_sha256": trainer.digest(args.csv),
        "parent_sha256": trainer.digest(args.checkpoint) if args.checkpoint else None,
        "start": "checkpoint" if args.checkpoint else f"official-topiq_{mode}",
    }
    # 在独立验证集比较新旧模型。第 0 轮就是本次训练开始前的模型。
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".r01-training-", dir=args.out.parent) as folder:
        best_file = Path(folder) / "best.pt"
        best_mae = math.inf
        for epoch in range(args.epochs + 1):
            if epoch:
                trainer.training_mode(model, blocks)
                for images, scores in training:
                    optimizer.zero_grad(set_to_none=True)
                    predicted = predict(*trainer.move(images, device))
                    scores = scores.to(device)
                    loss_kind = args.loss if len(scores) > 1 else "mse"
                    loss = st.batch_loss(predicted, scores, loss_kind)
                    if not torch.isfinite(loss):
                        raise ValueError("损失值异常，请检查输入和学习率")
                    loss.backward()
                    trainer.nn.utils.clip_grad_norm_(trainable, 5.0, error_if_nonfinite=True)
                    optimizer.step()
                    scheduler.step()
            model.eval()
            predicted, scores = trainer.collect(predict, validation, device)
            mae = 9 * (predicted - scores).abs().mean().item()
            print(f"第 {epoch} 轮，验证集平均绝对误差 {mae:.4f} 分（原始 1–10 分）", flush=True)
            if mae < best_mae:
                best_mae, best_epoch = mae, epoch
                torch.save({
                    "format": FORMAT, "mode": mode, "styles": list(st.STYLES),
                    "model": model.state_dict(), "settings": settings,
                    "epoch": epoch, "val_mae_1_to_10": mae,
                }, best_file)
        # 同一文件系统内原子发布，若另一任务创建了目标文件则拒绝覆盖。
        os.link(best_file, args.out)
    print(f"已保存第 {best_epoch} 轮：{args.out.resolve()}")


def main():
    args = parse_args()
    if sys.version_info < (3, 11):
        raise ValueError("项目的 R01 训练工具需要 Python 3.11 或更新版本")
    trainer = load_project(args.repo)
    torch = trainer.torch
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(default_device if args.device == "auto" else args.device)
    if args.command == "train":
        trainer.seed_everything(args.seed, device)
    mode, model = load_start(args, trainer)
    model.to(device)
    if args.command == "train":
        train(args, trainer, mode, model, device)
        return
    if (mode == "fr") != (args.reference is not None):
        raise ValueError("NR 只传 --image；FR 必须同时传 --image 与 --reference")
    paths = [args.image] if mode == "nr" else [args.image, args.reference]
    model.eval()
    with torch.inference_mode():
        images = [trainer.st.image_tensor(path, trainer.st.SIZE).unsqueeze(0).to(device) for path in paths]
        scores = model.forward_cross_attention(*images).sigmoid()[0]
    if scores.shape != (len(trainer.st.STYLES),) or not torch.isfinite(scores).all():
        raise ValueError("模型输出维度或分数异常")
    print(json.dumps(dict(zip(trainer.st.STYLES, scores.tolist(), strict=True)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ImportError) as error:
        raise SystemExit(str(error)) from error
