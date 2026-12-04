#!/usr/bin/env python3
"""Train or compare Style-TOPIQ using the prepared human-adjusted train/dev labels."""

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import sys


PIPELINE = Path("results/A3/new10-pipeline")
VARIANTS = {
    "head-only": (),
    "post-attention": (),
    "layer4": ("layer4",),
    "layer3+4": ("layer3", "layer4"),
}
DEV_PREFIX = "prediction_"
MISMATCH_PREFIX = "reference_mismatch_"


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite number")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="existing a2-a3-experiments checkout")
    parser.add_argument("--ratings", type=Path, required=True, help="prepared human adjustment CSV")
    parser.add_argument("--ratings-sha256", help="expected SHA-256 for an approved ratings revision")
    parser.add_argument("--asset-root", type=Path, help="root of restored image paths, default --repo")
    parser.add_argument("--output", type=Path, required=True, help="new directory for this run")
    parser.add_argument("--mode", choices=("nr", "fr"), required=True)
    parser.add_argument("--variant", choices=(*VARIANTS, "frozen-v1"), required=True)
    parser.add_argument("--init", choices=("official", "transfer-nr"), help="default official; FR can also transfer KonIQ")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--batch-size", type=positive_int, default=4)
    parser.add_argument("--epochs", type=positive_int, default=12)
    parser.add_argument("--head-lr", type=positive_float, default=1e-4)
    parser.add_argument("--backbone-lr", type=positive_float, default=1e-5)
    parser.add_argument("--loss", choices=("mse", "smooth-plcc"), default="smooth-plcc")
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads", type=positive_int, default=2)
    parser.add_argument("--smoke-only", action="store_true", help="one real training update and gradient/BN verification")
    args = parser.parse_args(argv)
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    if args.output.exists():
        parser.error("--output must be a new directory")
    if args.variant == "frozen-v1":
        if args.smoke_only or args.init:
            parser.error("frozen-v1 uses its archived initialization and only evaluates dev")
    elif args.mode == "nr" and args.init == "transfer-nr":
        parser.error("transfer-nr initialization is only for FR")
    if args.variant != "frozen-v1" and args.loss == "smooth-plcc" and args.batch_size < 2:
        parser.error("smooth-plcc needs --batch-size >= 2")
    return args


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_dependencies(repo):
    global torch, nn, np, st
    import numpy as np
    import torch
    from torch import nn

    from topiq_data import load_rows

    source = repo / PIPELINE / "style_topiq.py"
    if not source.is_file():
        raise FileNotFoundError(source)
    sys.path.insert(0, str(source.parent))
    st = importlib.import_module("style_topiq")
    if Path(st.__file__).resolve() != source.resolve():
        raise RuntimeError("style_topiq did not resolve to --repo")
    return load_rows


def verify_assets(rows, root, mode, expected_styles, splits):
    seen_paths = {}
    for split in splits:
        if len(rows[split]) < 2:
            raise ValueError(f"Need multiple rows in {split}")
        for row in rows[split]:
            scores = row["scores"]
            if len(scores) != expected_styles or not all(math.isfinite(x) and 0 <= x <= 1 for x in scores):
                raise ValueError(f"Invalid adjusted labels for {row['id']}")
            roles = ("target", "reference") if mode == "fr" else ("target",)
            for role in roles:
                path = (root / row[f"{role}_path"]).resolve()
                if not path.is_relative_to(root):
                    raise ValueError(f"Image path leaves --asset-root: {row['id']} {role}")
                if path not in seen_paths:
                    seen_paths[path] = digest(path)
                if seen_paths[path] != row[f"{role}_sha256"]:
                    raise ValueError(f"Image SHA-256 mismatch: {row['id']} {role}")
    print(f"Verified {len(seen_paths)} image files", flush=True)


class Images:
    """Map verified file rows to canonical v1 input tensors."""

    def __init__(self, rows, root, mode):
        self.rows = rows
        self.root = root
        self.mode = mode

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        target = st.image_tensor(self.root / row["target_path"], st.SIZE)
        inputs = (target,)
        if self.mode == "fr":
            reference = st.image_tensor(self.root / row["reference_path"], st.SIZE)
            inputs += (reference,)
        return inputs, torch.tensor(row["scores"], dtype=torch.float32)


def mismatch_rows(rows):
    """Permute dev references bijectively across content groups and byte hashes."""
    ordered = sorted(range(len(rows)), key=lambda i: (rows[i]["group"], rows[i]["id"]))
    for shift in range(1, len(ordered)):
        pairing = list(zip(ordered, ordered[shift:] + ordered[:shift], strict=True))
        if all(rows[i]["group"] != rows[j]["group"] and
               rows[i]["reference_sha256"] != rows[j]["reference_sha256"] and
               rows[i]["target_sha256"] != rows[j]["reference_sha256"] for i, j in pairing):
            assigned = [None] * len(rows)
            for i, j in pairing:
                assigned[i] = dict(rows[i], reference_path=rows[j]["reference_path"],
                                   reference_sha256=rows[j]["reference_sha256"],
                                   mismatch_reference_id=rows[j]["id"])
            return assigned
    raise ValueError("No cyclic dev reference permutation meets the cross-group and byte checks")


def prepare_candidate(mode, init, variant, seed):
    model = st.make_network(mode, init)
    model.requires_grad_(False)
    torch.manual_seed(seed)
    model.score_linear = st.Preference(model, "mlp").head
    blocks = {"head": model.score_linear}
    if variant != "head-only":
        blocks.update(cross_attention=model.attn_blks, attention_pool=model.attn_pool)
    for layer in VARIANTS[variant]:
        blocks[layer] = getattr(model.semantic_model, layer)
    for block in blocks.values():
        block.requires_grad_(True)
    if "cross_attention" in blocks:
        # CFANet registers decoder self-attention although forward uses cross-attention only.
        for decoder in model.attn_blks:
            for layer in decoder.layers:
                layer.self_attn.requires_grad_(False)
    for part in model.modules():
        if isinstance(part, nn.modules.batchnorm._BatchNorm):
            part.requires_grad_(False)
    return model, blocks


def training_mode(model, blocks):
    # Match v1's frozen feature path. Gradients can still traverse frozen modules.
    model.eval()
    for name, block in blocks.items():
        if name not in ("layer3", "layer4"):
            block.train()
    for part in model.modules():
        if isinstance(part, nn.modules.batchnorm._BatchNorm):
            part.eval()


def prepare_frozen(mode, archive, spec, device):
    model = st.make_network(mode, spec["init"]).to(device).eval()
    head = st.Preference(model, spec["arch"]).to(device).eval()
    head.load_state_dict(torch.load(archive, map_location="cpu", weights_only=True), strict=True)
    capture = st.Capture(model)
    st.DEVICE = device

    def predict(*inputs):
        batch = inputs[0] if mode == "nr" else inputs
        tokens, pooled, _ = capture.run(batch)
        features = tokens.half().float() if spec["arch"] == "attention" else pooled
        return head(features)

    return predict, capture


def move(inputs, device):
    return tuple(image.to(device, non_blocking=device.type == "cuda") for image in inputs)


def collect(predict, loader, device):
    result, target = [], []
    with torch.inference_mode():
        for inputs, labels in loader:
            pred = predict(*move(inputs, device))
            bounded = torch.isfinite(pred) & (0 <= pred) & (pred <= 1)
            if pred.shape != labels.shape or not bounded.all():
                raise RuntimeError(f"Invalid dev prediction shape or values: {tuple(pred.shape)}")
            result.append(pred.cpu())
            target.append(labels)
    return torch.cat(result), torch.cat(target)


def metrics(pred, target):
    by_style = dict(zip(st.STYLES, st.stats(pred, target), strict=True))
    macro = {}
    for name in ("srcc", "plcc", "rmse"):
        values = [row[name] for row in by_style.values()]
        macro[name] = None if None in values else float(np.mean(values))
    return {"macro": macro, "styles": by_style}


def build_optimizer(model, blocks, args):
    groups = []
    included = set()
    for name, block in blocks.items():
        params = [p for p in block.parameters() if p.requires_grad]
        if not params or included.intersection(map(id, params)):
            raise RuntimeError(f"Empty or duplicate optimizer group: {name}")
        included.update(map(id, params))
        lr = args.backbone_lr if name in ("layer3", "layer4") else args.head_lr
        groups.append({"params": params, "lr": lr, "name": name})
    if {id(p) for p in model.parameters() if p.requires_grad} != included:
        raise RuntimeError("Optimizer groups and trainable parameters differ")
    return torch.optim.AdamW(groups)


def snapshot_smoke(model):
    trainable = {name: p.detach().cpu().clone() for name, p in model.named_parameters()
                 if p.requires_grad}
    bn = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            if module.training or any(p.requires_grad for p in module.parameters()):
                raise RuntimeError(f"BatchNorm must be frozen: {name}")
            bn[name] = {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
    if not bn:
        raise RuntimeError("Expected BatchNorm modules in the ResNet50 backbone")
    return trainable, bn


def verify_update(model, blocks, before):
    old_parameters, old_bn = before
    current_bn = dict(model.named_modules())
    for name, state in old_bn.items():
        if current_bn[name].training:
            raise RuntimeError(f"BatchNorm entered training mode: {name}")
        for key, actual in current_bn[name].state_dict().items():
            if not torch.equal(state[key], actual.cpu()):
                raise RuntimeError(f"BatchNorm changed: {name}.{key}")

    changed = set()
    for name, value in model.named_parameters():
        grad = value.grad
        if not value.requires_grad:
            if grad is not None:
                raise RuntimeError(f"Frozen parameter got gradient: {name}")
            continue
        if grad is None or not torch.isfinite(grad).all():
            raise RuntimeError(f"Missing or nonfinite trainable gradient: {name}")
        if torch.count_nonzero(grad).item() and not torch.equal(old_parameters[name], value.detach().cpu()):
            changed.add(id(value))
    changes = {name: sum(id(p) in changed for p in block.parameters()) for name, block in blocks.items()}
    if not all(changes.values()):
        raise RuntimeError(f"Expected nonzero-gradient updates in each optimizer group: {changes}")
    return {"updated_tensors_by_group": changes, "frozen_bn_modules": len(old_bn)}


def save_predictions(path, rows, prediction, mode, variant, mismatched=None, mismatch=None):
    fields = ["image_id", "training_split", "mode", "variant", *(DEV_PREFIX + s for s in st.STYLES)]
    if mismatched is not None:
        fields += ["mismatch_reference_id", *(MISMATCH_PREFIX + s for s in st.STYLES)]
    staged = path.with_suffix(".tmp")
    with staged.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for i, (row, pred) in enumerate(zip(rows, prediction.tolist(), strict=True)):
            record = [row["id"], "dev", mode, variant, *pred]
            if mismatched is not None:
                record += [mismatched[i]["mismatch_reference_id"], *mismatch[i].tolist()]
            writer.writerow(record)
    staged.replace(path)


def train_candidate(model, blocks, loader, dev, device, args, output, protocol):
    def predict(*inputs):
        return model.forward_cross_attention(*inputs).sigmoid()

    optimizer = build_optimizer(model, blocks, args)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(loader))
    trainable = [p for p in model.parameters() if p.requires_grad]
    smoke, best, trace = None, None, []
    for epoch in range(1, args.epochs + 1):
        training_mode(model, blocks)
        loss_sum, count = 0.0, 0
        for inputs, target in loader:
            optimizer.zero_grad(set_to_none=True)
            before = snapshot_smoke(model) if smoke is None else None
            pred = predict(*move(inputs, device))
            target = target.to(device)
            if pred.shape != target.shape:
                raise RuntimeError(f"Unexpected training prediction shape: {tuple(pred.shape)}")
            loss_name = args.loss if len(target) > 1 else "mse"
            loss = st.batch_loss(pred, target, loss_name)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 5.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            if before is not None:
                smoke = verify_update(model, blocks, before)
                st.dump_json(output / "gradient_smoke.json", smoke)
                del before
                if args.smoke_only:
                    return predict, None, smoke
            loss_sum += loss.item() * len(target)
            count += len(target)
        model.eval()
        pred, target = collect(predict, dev, device)
        report = metrics(pred, target)
        record = dict(epoch=epoch, train_loss=loss_sum / count, dev=report)
        trace.append(record)
        st.dump_json(output / "dev_trace.json", trace)
        score = report["macro"]["srcc"]
        print(f"epoch {epoch}/{args.epochs} dev macro SRCC {score}", flush=True)
        if score is not None and (best is None or score > best["dev"]["macro"]["srcc"]):
            best = record
            stage = output / "best.partial"
            torch.save({"model": model.state_dict(), "protocol": protocol, "selection": best}, stage)
            stage.replace(output / "best.pt")
    if best is None:
        raise RuntimeError("No epoch has a defined ten-style macro dev SRCC")
    saved = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model"], strict=True)
    return predict, best, smoke


def seed_everything(seed, device):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def main(argv=None):
    args = parse_args(argv)
    repo = args.repo.resolve(strict=True)
    asset_root = (args.asset_root or repo).resolve(strict=True)
    output = args.output.resolve()
    ratings = args.ratings.resolve(strict=True)
    # Set before importing torch so applicable CUDA matmul dispatch is reproducible.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    load_rows = load_dependencies(repo)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"Unavailable execution device: {device}")
    torch.set_num_threads(args.threads)
    seed_everything(args.seed, device)
    ratings_sha = digest(ratings)
    rows, metadata = load_rows(repo, ratings, expected_sha256=args.ratings_sha256)
    if ratings_sha != digest(ratings):
        raise RuntimeError("The adjusted ratings changed while loading")
    if set(rows) != {"train", "dev"} or tuple(st.STYLES) != tuple(metadata["styles"]):
        raise ValueError("Expected train/dev rows and ten ordered preference styles")
    freeze_receipt = repo / PIPELINE / "style_topiq_frozen.json"
    frozen = json.loads(freeze_receipt.read_text(encoding="utf-8"))
    archive = None
    init = args.init or "official"
    if args.variant == "frozen-v1":
        if tuple(frozen["styles"]) != tuple(st.STYLES):
            raise ValueError("Archived v1 styles do not match the trainer's output order")
        spec = frozen["models"][args.mode]
        init = spec["init"]
        archive = freeze_receipt.parent / spec["checkpoint"]
        if digest(archive) != spec["checkpoint_sha256"]:
            raise ValueError("Archived v1 checkpoint SHA-256 mismatch")
    weight_path = st.FR_WEIGHTS if args.mode == "fr" and init == "official" else st.NR_WEIGHTS
    weight_sha = digest(weight_path)
    archived_inputs = frozen["input_sha256"]
    if archived_inputs[weight_path.relative_to(repo).as_posix()] != weight_sha:
        raise ValueError("Official base checkpoint SHA-256 differs from the archived v1 receipt")
    asset_splits = ("dev",) if archive is not None else ("train",) if args.smoke_only else ("train", "dev")
    verify_assets(rows, asset_root, args.mode, len(st.STYLES), asset_splits)

    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    protocol = dict(schema=1, settings=settings, init=init, device=str(device), torch=str(torch.__version__),
                    styles=list(st.STYLES), split_counts={split: len(items) for split, items in rows.items()},
                    verified_asset_splits=list(asset_splits),
                    ratings_sha256=ratings_sha, adjusted_data=metadata, base_checkpoint_sha256=weight_sha,
                    pipeline_sha256=digest(repo / PIPELINE / "style_topiq.py"),
                    trainer_sha256=digest(Path(__file__)), test_used=0, historical_selection_used=0)
    if archive:
        protocol["frozen_v1_checkpoint_sha256"] = spec["checkpoint_sha256"]
    output.mkdir(parents=True, exist_ok=False)
    st.dump_json(output / "protocol.json", protocol)

    def loader(dataset_rows, shuffle=False):
        generator = torch.Generator().manual_seed(args.seed)
        return torch.utils.data.DataLoader(
            Images(dataset_rows, asset_root, args.mode), batch_size=args.batch_size,
            shuffle=shuffle, generator=generator, num_workers=args.workers,
            pin_memory=device.type == "cuda")

    dev_loader = loader(rows["dev"])
    smoke, selection, capture = None, None, None
    if archive:
        predict, capture = prepare_frozen(args.mode, archive, spec, device)
    else:
        model, blocks = prepare_candidate(args.mode, init, args.variant, args.seed)
        # FR bootstrap fixes its own seed, so restore the requested training seed.
        seed_everything(args.seed, device)
        model.to(device)
        predict, selection, smoke = train_candidate(model, blocks, loader(rows["train"], True),
                                                    dev_loader, device, args, output, protocol)
        if args.smoke_only:
            print(json.dumps(smoke), flush=True)
            return
    pred, target = collect(predict, dev_loader, device)
    matched = metrics(pred, target)
    if selection is not None and matched["macro"] != selection["dev"]["macro"]:
        raise RuntimeError("Reloaded checkpoint does not reproduce the selected dev metrics")
    mismatched = mismatch = diagnosis = None
    if args.mode == "fr":
        mismatched = mismatch_rows(rows["dev"])
        mismatch, _ = collect(predict, loader(mismatched), device)
        diagnosis = {
            "metrics_against_same_preference_labels": metrics(mismatch, target),
            "mean_abs_prediction_change": (pred - mismatch).abs().mean().item(),
            "mean_matched_minus_mismatched": (pred - mismatch).mean().item(),
            "matched_preference_win_rate": (pred > mismatch).float().mean().item(),
        }
    if capture is not None:
        capture.remove()
    predictions = output / "dev_predictions.csv"
    save_predictions(predictions, rows["dev"], pred, args.mode, args.variant, mismatched, mismatch)
    st.dump_json(output / "dev_report.json",
                 dict(variant=args.variant, mode=args.mode, init=init, dev=matched,
                      ref_mismatch=diagnosis, selection=selection, gradient_smoke=smoke,
                      dev_predictions_sha256=digest(predictions),
                      checkpoint_sha256=digest(output / "best.pt") if selection else None))
    print(f"dev macro SRCC {matched['macro']['srcc']}", flush=True)


if __name__ == "__main__":
    main()
