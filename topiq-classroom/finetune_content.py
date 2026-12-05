"""在现有 R02 内容头上继续训练，输出可供项目 fr_predict.py 加载的新内容头。

CSV 每行是一对图片。score 是这对图片的内容保留分（0～1），tier 标注
matched（正确参考）、mismatched（错配参考）或 degraded（同源降质参考）。
同一原图的所有版本放在同一 split。每个 split 内构造错配参考。
"""

import argparse
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from train_topiq import IMAGE_SIZE, copy_weights, read_samples


def extract_features(rows, base, project, device, batch_size):
    import torch
    from preference_model.omni22.topiq import image_tensor

    features = []
    for offset in range(0, len(rows), batch_size):
        batch = rows[offset:offset + batch_size]
        target = torch.stack([image_tensor(paths[0], IMAGE_SIZE) for paths, _, _ in batch])
        reference = torch.stack([image_tensor(paths[1], IMAGE_SIZE) for paths, _, _ in batch])
        pairs, _ = project.extract_batch(base, target.to(device), reference.to(device))
        features.append(pairs)
    targets = torch.tensor([score for _, score, _ in rows], dtype=torch.float32, device=device)
    return torch.cat(features), targets


def matched_pairs(rows, device):
    import torch

    matched = [i for i, (_, _, tier) in enumerate(rows) if tier == "matched"]
    if not matched:
        raise ValueError("训练集需要至少一条 matched 记录来计算内容分的校准中心")
    true_ref = {}
    for i in matched:
        true_ref.setdefault(rows[i][0][0], i)
    ranking = []
    for i, (paths, _, tier) in enumerate(rows):
        if tier == "mismatched" and paths[0] in true_ref:
            original = true_ref[paths[0]]
            if rows[original][0][1] == paths[1]:
                raise ValueError(f"同一对图片被同时标为 matched 和 mismatched：{paths}")
            ranking.append((original, i))
    return (torch.tensor(matched, device=device),
            torch.tensor(ranking, dtype=torch.long, device=device).reshape(-1, 2))


def fine_tune(args):
    import torch
    from torch.nn import functional as F

    if os.path.lexists(args.out):
        raise FileExistsError(f"请为本次训练选择新输出文件：{args.out}")
    if min(args.batch, args.epochs) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("epochs、batch 必须为正整数，lr 必须是大于零的有限数值")
    if args.alpha is not None and (not math.isfinite(args.alpha) or args.alpha < 0):
        raise ValueError("alpha 需要是大于或等于零的有限数值")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("当前设备没有可用的 CUDA，可指定 --device cpu")
    data = read_samples(args.csv, "fr", with_tier=True)
    matched, ranking = matched_pairs(data["train"], device)
    repo = args.repo.expanduser().resolve(strict=True)
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "fr-r02"))
    import fr_content as project

    if Path(project.__file__).resolve() != repo / "fr-r02" / "fr_content.py":
        raise ValueError("请将 --repo 指向含有 fr-r02/fr_content.py 的项目根目录")
    torch.manual_seed(args.seed)
    base_hash = project.file_sha256(args.base)
    head_hash = project.file_sha256(args.head)
    try:
        head, original_alpha = project.load_head(args.head, args.base, device)
    except (KeyError, ValueError) as exc:
        raise ValueError(f"请为 --head 提供与 --base 这份 R01 FR 基座配套的 R02 内容头。原始信息：{exc}") from exc
    base = project.load_base(repo, args.base, device, expected_sha256=base_hash)
    alpha = original_alpha if args.alpha is None else args.alpha
    print(f"提取冻结基座的特征，训练 {len(data['train'])} 对，验证 {len(data['val'])} 对", flush=True)
    x, y = extract_features(data["train"], base, project, device, args.batch)
    val_x, val_y = extract_features(data["val"], base, project, device, args.batch)
    del base
    if x.shape[1] != head.input_dim:
        raise ValueError("提取到的特征维数与原内容头不一致")
    # 现有头已含训练时的 feature_mean 和 feature_scale。直接沿用这两个缓冲区。
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr)

    def validation_loss():
        head.eval()
        with torch.no_grad():
            value = F.smooth_l1_loss(head(val_x), val_y, beta=0.10).item()
        if not math.isfinite(value):
            raise ValueError("内容头的验证误差出现非有限值")
        return value

    best_epoch, best_loss, best_state = 0, validation_loss(), copy_weights(head)
    history = [{"epoch": 0, "val_smooth_l1": best_loss}]
    print(f"第 0 轮（原内容头）  val_SmoothL1={best_loss:.6f}  可做排序的训练对数={len(ranking)}", flush=True)
    for epoch in range(1, args.epochs + 1):
        head.train()
        epoch_loss = 0.0
        for index in torch.randperm(len(y), device=device).split(args.batch):
            optimizer.zero_grad(set_to_none=True)
            loss = F.smooth_l1_loss(head(x[index]), y[index], beta=0.10)
            if len(ranking):
                sample = torch.randint(len(ranking), (len(index),), device=device)
                ranked = head(x[ranking[sample]])
                loss = loss + 0.10 * F.relu(0.10 - ranked[:, 0] + ranked[:, 1]).mean()
            if not torch.isfinite(loss):
                raise ValueError("内容头的训练误差出现非有限值")
            loss.backward()
            optimizer.step()
            epoch_loss += loss.detach().item() * len(index)
        val_loss = validation_loss()
        train_loss = epoch_loss / len(y)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_smooth_l1": val_loss})
        print(f"第 {epoch}/{args.epochs} 轮  train_loss={train_loss:.6f}  val_SmoothL1={val_loss:.6f}", flush=True)
        if val_loss < best_loss:
            best_epoch, best_loss, best_state = epoch, val_loss, copy_weights(head)
    head.load_state_dict(best_state, strict=True)
    head.eval()
    with torch.no_grad():
        head.anchor.copy_(head(x[matched]).mean())
    metadata = {
        "parent_head_sha256": head_hash, "best_epoch": best_epoch,
        "val_smooth_l1": best_loss, "history": history, "lr": args.lr, "batch": args.batch,
        "seed": args.seed, "ranking_pairs": len(ranking),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as scratch:
        staged = Path(scratch) / "head.pt"
        project.save_head(staged, head.cpu(), args.base, alpha, metadata=metadata)
        if torch.load(staged, map_location="cpu", weights_only=True)["base_sha256"] != base_hash:
            raise ValueError("训练期间基座文件发生了变化，请检查输入后重新运行")
        os.link(staged, args.out)
    print(f"已保存 {args.out}，最优轮次 {best_epoch}，alpha={alpha:g}，新中心={head.anchor.item():.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, help_text in (
        ("repo", "a2-a3-experiments 仓库根目录"), ("base", "原 R01 FR 的 best.pt"),
        ("head", "与基座配套的旧 R02 内容头，如 a05.pt"), ("csv", "内容标注清单"),
        ("out", "本次要新建的内容头 .pt"),
    ):
        parser.add_argument("--" + name, required=True, type=lambda value: Path(value).expanduser(), help=help_text)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--alpha", type=float, help="输出头的校正强度，默认沿用旧头")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    try:
        fine_tune(parser.parse_args())
    except KeyError as exc:
        parser.exit(1, f"请核对 --base 为 R01 FR best.pt、--head 为配套 R02 内容头。缺少字段 {exc}\n")
    except (ValueError, OSError, ModuleNotFoundError) as exc:
        parser.exit(1, f"运行提示：{exc}\n")


if __name__ == "__main__":
    main()
