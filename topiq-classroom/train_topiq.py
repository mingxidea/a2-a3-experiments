"""TOPIQ 标量画质回归练习，适用 pyiqa 0.1.13 和 PyTorch 2.8。

CSV 的一行对应一张待评图。列为 image,reference,score,split,group。
NR 可以省掉 reference 列。score 是你给的 0～1 质量分，分值越大越好。
把同一原图的所有版本分入同一个 group，并统一放进 train 或 val。
CSV 中的图片路径从 CSV 所在目录起算。运行 train --help 查看训练选项。
"""

import argparse
import csv
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory


IMAGE_SIZE = 256
FORMAT = "topiq-classroom-scalar-v1"


def read_samples(csv_path, mode, *, with_tier=False):
    """返回训练与验证样本，并在开始耗时计算前核对路径、标签和分组。"""
    splits = {"train": [], "val": []}
    group_split = {}
    asset_split = {}
    csv_path = csv_path.expanduser().resolve()
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        needed = {"image", "score", "split", "group"}
        if mode == "fr":
            needed.add("reference")
        if with_tier:
            needed.add("tier")
        missing = needed.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"CSV 缺少列 {', '.join(sorted(missing))}")
        for row in reader:
            line = reader.line_num
            split = (row["split"] or "").strip()
            group = (row["group"] or "").strip()
            if split not in splits or not group:
                raise ValueError(f"CSV 第 {line} 行需要 train 或 val，以及非空的 group")
            if group_split.setdefault(group, split) != split:
                raise ValueError(f"CSV 第 {line} 行的同源组 {group} 跨越了训练集和验证集")
            try:
                score = float(row["score"])
            except (TypeError, ValueError):
                raise ValueError(f"CSV 第 {line} 行的 score 需要是 0～1 的数字") from None
            if not 0 <= score <= 1:
                raise ValueError(f"CSV 第 {line} 行的 score 超出 0～1 范围")
            paths = []
            for field in (("image", "reference") if mode == "fr" else ("image",)):
                value = (row[field] or "").strip()
                path = (csv_path.parent / Path(value).expanduser()).resolve()
                if not value or not path.is_file():
                    raise ValueError(f"CSV 第 {line} 行的 {field} 图片不存在：{path}")
                if asset_split.setdefault(path, split) != split:
                    raise ValueError(f"CSV 第 {line} 行的图片在训练集和验证集中重复使用：{path}")
                paths.append(path)
            sample = (paths, score)
            if with_tier:
                tier = (row["tier"] or "").strip()
                if tier not in ("matched", "mismatched", "degraded"):
                    raise ValueError(f"CSV 第 {line} 行的 tier 需要是 matched、mismatched 或 degraded")
                sample += (tier,)
            splits[split].append(sample)
    if not all(splits.values()):
        raise ValueError("CSV 至少需要一个 train 样本和一个独立 group 的 val 样本")
    return splits


def image_tensors(paths):
    from PIL import Image, ImageOps
    from torchvision.transforms.functional import pil_to_tensor

    tensors = []
    sizes = []
    for path in paths:
        with Image.open(path) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            sizes.append(rgb.size)
            resized = rgb.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)
            tensors.append(pil_to_tensor(resized).float().div_(255))
    if len(set(sizes)) > 1:
        raise ValueError(f"FR 需要同尺寸、画面位置对齐的图像：{list(zip(paths, sizes))}")
    return tuple(tensors)


class Samples:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        paths, score = self.rows[index]
        return image_tensors(paths), score


def network(mode, device, official):
    import pyiqa

    # 完整 TOPIQ 权重已包含 ResNet。两个开关都为 False 就是随机起点。
    # .net 暴露可求梯度的网络，保留官方的单输出头。
    return pyiqa.create_metric(
        f"topiq_{mode}", device=device, pretrained=official, backbone_pretrain=False
    ).net


def load_checkpoint(path):
    import torch

    saved = torch.load(path.expanduser(), map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or saved.get("format") != FORMAT:
        raise ValueError("请选择本教学脚本产生的单分数 .pt。项目十风格权重使用 R01/R02 入口。")
    if saved.get("mode") not in ("nr", "fr") or saved.get("image_size") != IMAGE_SIZE:
        raise ValueError("权重文件的模型模式或输入尺寸与本例不一致")
    return saved


def trainable_layers(net, scope):
    from torch import nn

    groups = {
        "head": (net.score_linear,),
        "attention": (net.score_linear, net.attn_blks, net.attn_pool),
        "all": (net,),
    }[scope]
    net.requires_grad_(False)
    for group in groups:
        group.requires_grad_(True)
    # 沿用官方 ResNet TOPIQ 固定 BatchNorm 的处理。
    for module in net.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.requires_grad_(False)
    return groups


def run_epoch(net, loader, device, groups=(), optimizer=None):
    import torch
    from torch import nn

    training = optimizer is not None
    net.eval()
    if training:
        for group in groups:
            group.train()
        for module in net.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
    total = 0.0
    with torch.set_grad_enabled(training):
        for inputs, scores in loader:
            scores = scores.to(device, dtype=torch.float32)
            inputs = tuple(image.to(device) for image in inputs)
            if training:
                optimizer.zero_grad(set_to_none=True)
            predictions = net(*inputs).squeeze(-1)
            loss = nn.functional.mse_loss(predictions, scores)
            if not torch.isfinite(loss):
                raise ValueError("训练或验证误差出现非有限值，请核对输入和学习率")
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()
            total += loss.detach().item() * len(scores)
    return total / len(loader.dataset)


def copy_weights(net):
    return {key: tensor.detach().to("cpu", copy=True) for key, tensor in net.state_dict().items()}


def train(args, device):
    import torch
    from torch.utils.data import DataLoader

    out = args.out.expanduser()
    if os.path.lexists(out):
        raise FileExistsError(f"输出已存在，请给本次实验取新文件名：{out}")
    if min(args.epochs, args.batch) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("epochs、batch 必须为正整数，lr 必须是大于零的有限数值")
    start = "checkpoint" if args.from_checkpoint else (args.start or "official")
    scope = args.scope or ("all" if start == "random" else "head")
    if start == "random" and scope != "all":
        raise ValueError("随机起点请使用 --scope all，让特征提取层也参与学习")
    rows = read_samples(args.csv, args.mode)
    torch.manual_seed(args.seed)
    train_data = DataLoader(Samples(rows["train"]), batch_size=args.batch, shuffle=True)
    val_data = DataLoader(Samples(rows["val"]), batch_size=args.batch)
    net = network(args.mode, device, official=start == "official")
    if args.from_checkpoint:
        saved = load_checkpoint(args.from_checkpoint)
        if saved["mode"] != args.mode:
            raise ValueError(f"旧权重属于 {saved['mode'].upper()}，请核对 --mode")
        net.load_state_dict(saved["model"], strict=True)
        del saved
    groups = trainable_layers(net, scope)
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    history = []
    best_mse, best_epoch, best_weights = math.inf, 0, None
    print(f"{args.mode.upper()} · {device} · 起点 {start} · 更新 {scope} · "
          f"训练 {len(train_data.dataset)} 张 / 验证 {len(val_data.dataset)} 张", flush=True)
    if start != "random":
        best_mse = run_epoch(net, val_data, device)
        best_weights = copy_weights(net)
        history.append({"epoch": 0, "val_mse": best_mse})
        print(f"训练前  val_MSE={best_mse:.6f}", flush=True)
    for epoch in range(1, args.epochs + 1):
        train_mse = run_epoch(net, train_data, device, groups, optimizer)
        val_mse = run_epoch(net, val_data, device)
        history.append({"epoch": epoch, "train_mse": train_mse, "val_mse": val_mse})
        print(f"第 {epoch}/{args.epochs} 轮  train_MSE={train_mse:.6f}  val_MSE={val_mse:.6f}", flush=True)
        if val_mse < best_mse:
            best_mse, best_epoch, best_weights = val_mse, epoch, copy_weights(net)
    artifact = {
        "format": FORMAT, "mode": args.mode, "image_size": IMAGE_SIZE, "model": best_weights,
        "start": start, "parent": str(args.from_checkpoint) if args.from_checkpoint else None,
        "scope": scope, "lr": args.lr, "batch": args.batch, "seed": args.seed,
        "best_epoch": best_epoch, "val_mse": best_mse, "history": history,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as scratch:
        staged = Path(scratch) / "best.pt"
        torch.save(artifact, staged)
        os.link(staged, out)  # 在完整写入后发布，同时防止覆盖已有文件。
    print(f"已保存 {out}，最优轮次 {best_epoch}，验证 MSE={best_mse:.6f}")


def predict(args, device):
    import torch

    saved = load_checkpoint(args.checkpoint)
    mode = saved["mode"]
    if (mode == "fr") != bool(args.reference):
        raise ValueError(f"{mode.upper()} 权重需要" + ("待评图与 --reference 参考图" if mode == "fr" else "一张待评图"))
    net = network(mode, device, official=False)
    net.load_state_dict(saved["model"], strict=True)
    net.eval()
    paths = [args.image, args.reference] if args.reference else [args.image]
    with torch.inference_mode():
        inputs = [x.unsqueeze(0).to(device) for x in image_tensors([p.expanduser() for p in paths])]
        result = net(*inputs).item()
    print(f"{mode.upper()} 预测分  {result:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train", help="使用有标签的图片训练单分数模型")
    fit.add_argument("--mode", choices=("nr", "fr"), required=True)
    fit.add_argument("--csv", type=Path, required=True, help="含 train 和 val 的图片清单")
    fit.add_argument("--out", type=Path, required=True, help="本次要新建的 .pt 文件")
    origin = fit.add_mutually_exclusive_group()
    origin.add_argument("--start", choices=("official", "random"), help="完整官方权重（默认）或随机权重")
    origin.add_argument("--from-checkpoint", type=Path, help="从这个教学脚本已保存的 .pt 继续学习")
    fit.add_argument("--scope", choices=("head", "attention", "all"), help="更新评分头、头加后段注意力、或全网")
    fit.add_argument("--lr", type=float, default=1e-4, help="学习率，默认 0.0001")
    fit.add_argument("--batch", type=int, default=4, help="每批图片数，默认 4")
    fit.add_argument("--epochs", type=int, default=8, help="遍历训练集的轮数，默认 8")
    fit.add_argument("--seed", type=int, default=42, help="随机种子，默认 42")
    score = commands.add_parser("predict", help="读回教学模型，给一张图片打分")
    score.add_argument("--checkpoint", type=Path, required=True)
    score.add_argument("--image", type=Path, required=True, help="待评图")
    score.add_argument("--reference", type=Path, help="FR 使用的同内容对齐参考图")
    for command in (fit, score):
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="默认优先 CUDA")
    args = parser.parse_args()
    try:
        import torch

        selected = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        if selected == "cuda" and not torch.cuda.is_available():
            raise ValueError("当前环境未检测到 CUDA，请用 --device cpu 或检查 GPU 环境")
        if args.command == "train":
            train(args, torch.device(selected))
        else:
            predict(args, torch.device(selected))
    except (ValueError, OSError, ModuleNotFoundError) as exc:
        parser.exit(1, f"运行提示：{exc}\n")


if __name__ == "__main__":
    main()
