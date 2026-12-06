"""Train and select A4 Style-TOPIQ R03 candidates on pinned Omni train/dev images."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import sys


SIZE = 256
EMA_DECAY = 0.995
# Canonical main-ten fields from the byte-verified prepare_inputs.py output.
MAIN10_SHA256 = "117994ac5075d670584f3b9f91bf47d5736050f49494525ed536313e7d459a0c"


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "asset-root", "manifest", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--mode", choices=("nr", "fr"), required=True)
    p.add_argument("--variant", choices=("post-attention", "mid-bridge", "mid-bridge-layer4"),
                   default="post-attention")
    p.add_argument("--gate-init", choices=("transfer", "zero-last", "kadid"), default="transfer")
    p.add_argument("--init-checkpoint", type=Path, help="R03 best.pt from a preceding stage")
    p.add_argument("--seed", type=int, default=20261120)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--batch-size", type=int, choices=(16, 32), default=32)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--head-lr", type=float, default=1e-4)
    p.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    p.add_argument("--device", default="cuda")
    p.add_argument("--plcc-weight", type=float, choices=(.15, .25, .50), default=.25)
    p.add_argument("--plcc-queue-size", type=int, choices=(0, 64))
    p.add_argument("--rank-loss", choices=("plcc", "pairwise"), default="plcc")
    p.add_argument("--crop", action="store_true", help="synchronize a light random crop on 256px inputs")
    p.add_argument("--no-flip", action="store_true")
    p.add_argument("--reference-rank-weight", choices=(0, .05), type=float, default=0)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--degraded-cache", type=Path, help="SHA-addressed archived degraded-reference PNGs")
    p.add_argument("--rgb-cache", type=Path, help="verified canonical 256px RGB cache for targets/references")
    p.add_argument("--no-dev-tiers", action="store_true", help="explicitly defer the final archived FR tier evaluation")
    p.add_argument("--smoke-only", action="store_true", help="one verified optimizer update on a full real batch")
    p.add_argument("--resume", action="store_true", help="resume the last committed epoch or retry final evaluation")
    a = p.parse_args(argv)
    if min(a.epochs, a.patience, a.threads, a.eval_batch_size) < 1 or a.workers < 0:
        p.error("epochs, patience, eval-batch-size and threads must be positive; workers must be nonnegative")
    if not math.isfinite(a.head_lr) or a.head_lr <= 0 or not 0 <= a.seed < 2 ** 32:
        p.error("head-lr must be positive and finite, seed must be in [0, 2**32)")
    if a.plcc_queue_size is None:
        a.plcc_queue_size = 64 if a.rank_loss == "plcc" else 0
    if a.rank_loss == "pairwise" and a.plcc_queue_size:
        p.error("pairwise uses current-batch pairs. Set --plcc-queue-size 0")
    if a.reference_rank_weight and a.mode != "fr":
        p.error("the reference regularizer requires FR")
    if a.variant == "mid-bridge-layer4" and not a.init_checkpoint:
        p.error("layer4 is stage B and needs --init-checkpoint from a mid-bridge run")
    return a


def load_libraries(repo):
    global np, torch, Image, ImageOps, r03_model, objective, legacy, evaluate, STYLES
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    import r03_model
    import r03_objective as objective

    sys.path.insert(0, str(repo / "style-topiq-r01-training"))
    import topiq_train as legacy
    import topiq_evaluate as evaluate
    from topiq_data import STYLES
    legacy.load_dependencies(repo)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def write_json(path, value):
    staged = path.with_suffix(path.suffix + ".part")
    staged.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    staged.replace(path)


def save_state(path, value):
    staged = path.with_suffix(".pt.part")
    torch.save(value, staged)
    staged.replace(path)


def load_manifest(path, root, mode):
    manifest = json.loads(path.read_bytes())
    rows = manifest["splits"]
    if manifest["schema"] != 1 or tuple(manifest["styles"]) != STYLES or set(rows) != {"train", "dev"}:
        raise ValueError("Expected the R03 train/dev main-ten manifest")
    fields = ("id", "group", "author_style", "target_path", "reference_path",
              "target_sha256", "reference_sha256", "scores")
    pinned = {}
    for split, items in rows.items():
        items.sort(key=lambda row: row["id"])
        if any(row.get("training_split", split) != split for row in items):
            raise ValueError(f"Mislabeled {split} row")
        for row in items:
            row["training_split"] = split
        pinned[split] = [{key: row[key] for key in fields} for row in items]
    if hashlib.sha256(canonical_bytes(pinned)).hexdigest() != MAIN10_SHA256:
        raise ValueError("IDs, groups, images or fractional labels differ from the pinned train/dev data")
    legacy.verify_assets(rows, root, mode, len(STYLES), ("train", "dev"))
    return rows


def transform_params(seed, epoch, index, flip, crop):
    rng = random.Random(f"r03/augment/{seed}/{epoch}/{index}")
    mirror = flip and rng.random() < 0.5
    box = None
    if crop:
        for _ in range(10):
            area = rng.uniform(.85, 1.0) * SIZE ** 2
            ratio = math.exp(rng.uniform(math.log(.95), math.log(1.05)))
            w, h = round(math.sqrt(area * ratio)), round(math.sqrt(area / ratio))
            if w <= SIZE and h <= SIZE:
                x, y = rng.randrange(SIZE - w + 1), rng.randrange(SIZE - h + 1)
                box = (x, y, x + w, y + h)
                break
    return mirror, box


def image_tensor(path, transform, cache=None):
    mirror, box = transform
    if cache is None:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB").resize((SIZE, SIZE), Image.Resampling.BICUBIC)
    else:
        image = cache.image(path)
        if image.mode != "RGB" or image.size != (SIZE, SIZE):
            raise ValueError(f"Invalid cached RGB image for {path}")
    if box is not None:
        image = image.crop(box).resize((SIZE, SIZE), Image.Resampling.BICUBIC)
    if mirror:
        image = ImageOps.mirror(image)
    return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)


class Images:
    def __init__(self, rows, args, training=False, epoch=0):
        self.rows, self.root, self.mode = rows, args.asset_root, args.mode
        self.training, self.epoch, self.seed = training, epoch, args.seed
        self.flip, self.crop = training and not args.no_flip, training and args.crop
        self.cache_path, self.cache, self.cache_pid = args.rgb_cache, None, None

    def __len__(self):
        return len(self.rows)

    def transform(self, i):
        return transform_params(self.seed, self.epoch, i, self.flip, self.crop) if self.training else (False, None)

    def read(self, relative, transform):
        if self.cache_path is not None and self.cache_pid != os.getpid():
            from rgb_cache import FrozenRGB
            self.cache = FrozenRGB(self.cache_path, self.root)
            self.cache_pid = os.getpid()
        return image_tensor(self.root / relative, transform, self.cache)

    def __getstate__(self):
        return dict(self.__dict__, cache=None, cache_pid=None)

    def __getitem__(self, i):
        row = self.rows[i]
        transform = self.transform(i)
        inputs = (self.read(row["target_path"], transform),)
        if self.mode == "fr":
            inputs += (self.read(row["reference_path"], transform),)
        return inputs, torch.tensor(row["scores"], dtype=torch.float32), i

    def wrong_reference(self, anchor_index, rng):
        anchor = self.rows[anchor_index]
        for _ in range(len(self.rows)):
            other = self.rows[rng.randrange(len(self.rows))]
            if (anchor["group"] != other["group"]
                    and other["reference_sha256"] not in (anchor["reference_sha256"], anchor["target_sha256"])):
                return self.read(other["reference_path"], self.transform(anchor_index))
        raise RuntimeError(f"No cross-source train reference for {anchor['id']}")


def loader(dataset, args, *, training=False):
    # A per-epoch generator also isolates DataLoader's worker seeds from model dropout.
    gen = torch.Generator().manual_seed(args.seed + getattr(dataset, "epoch", 0))
    kwargs = dict(batch_size=args.batch_size if training else args.eval_batch_size,
                  shuffle=training, drop_last=training, generator=gen,
                  num_workers=args.workers, pin_memory=args.torch_device.type == "cuda")
    if args.workers:
        kwargs.update(prefetch_factor=1, persistent_workers=not training, worker_init_fn=initialize_worker)
    return torch.utils.data.DataLoader(dataset, **kwargs)


def initialize_worker(worker_id):
    # Spawn workers import this module afresh on platforms without fork.
    global np, torch, Image, ImageOps
    import numpy as np
    import torch
    from PIL import Image, ImageOps


def pixels(batch, device):
    x = batch.to(device=device, dtype=torch.float32, non_blocking=True)
    return x.div_(255.) if batch.dtype == torch.uint8 else x


def predict(model, inputs):
    if (torch.is_grad_enabled() and inputs[0].is_cuda
            and any(p.requires_grad for p in model.dim_reduce.parameters())):
        from r03_pool import DeterministicMidPools
        with DeterministicMidPools():
            return model.forward_cross_attention(*inputs).float().sigmoid()
    return model.forward_cross_attention(*inputs).float().sigmoid()


def collect(model, batches, device):
    model.eval()
    predictions, labels = [], []
    with torch.inference_mode():
        for inputs, target, _ in batches:
            pred = predict(model, [pixels(x, device) for x in inputs])
            if pred.shape != target.shape or not torch.isfinite(pred).all():
                raise FloatingPointError("Invalid development preference tensor")
            predictions.append(pred.cpu())
            labels.append(target)
    return torch.cat(predictions), torch.cat(labels)


def scores(pred, target):
    return evaluate.metrics(pred.numpy().astype("float64"), target.numpy().astype("float64"))


def selection(metrics):
    m = metrics["macro"]
    if any(m[k] is None for k in ("srcc", "plcc", "rmse")):
        return None
    return 0.5 * (m["srcc"] + m["plcc"] - m["rmse"])


def optimizer_for(model, groups, head_lr):
    factors = dict(weight_pool=.3, dim_reduce=.3, sa_attn_blks=.3, layer4=.05)
    names = {id(p) for p in model.parameters() if p.requires_grad}
    used, blocks = set(), []
    for name, module in groups.items():
        params = [p for p in module.parameters() if p.requires_grad]
        ids = set(map(id, params))
        if not ids or used & ids:
            raise ValueError(f"Optimizer group is empty or overlaps another: {name}")
        used.update(ids)
        base = head_lr * factors.get(name, 1.0)
        blocks.append(dict(params=params, name=name, lr=base, base_lr=base))
    if used != names:
        raise ValueError("Optimizer groups do not cover trainable parameters")
    return torch.optim.AdamW(blocks, weight_decay=.01)


def clone_cpu(state):
    return {name: tensor.detach().to(device="cpu", copy=True) for name, tensor in state.items()}


class Weights:
    """Frozen parameters and buffers are common to raw, EMA and restart checkpoints."""
    def __init__(self, model):
        self.raw = {name: p for name, p in model.named_parameters() if p.requires_grad}
        self.ema = {name: p.detach().clone() for name, p in self.raw.items()}

    def update(self):
        with torch.no_grad():
            torch._foreach_lerp_(list(self.ema.values()), list(self.raw.values()), 1.0 - EMA_DECAY)

    def load(self, destination, source):
        if destination.keys() != source.keys():
            raise ValueError("Trainable tensor names differ from the checkpoint")
        with torch.no_grad():
            for name, p in destination.items():
                if p.shape != source[name].shape:
                    raise ValueError(f"Shape mismatch for {name}")
                p.copy_(source[name])

    @contextmanager
    def use_ema(self):
        # Exchange the parameter storage without duplicating the frozen ResNet.
        def swap():
            for name, p in self.raw.items():
                p.data, self.ema[name] = self.ema[name], p.data
        swap()
        try:
            yield
        finally:
            swap()


def protocol(args):
    base = Path(__file__).resolve().parent
    pipeline = args.repo / "results/A3/new10-pipeline/style_topiq.py"
    paths = [Path(__file__), base / "r03_objective.py", base / "r03_model.py", pipeline,
             args.repo / "style-topiq-r01-training/topiq_train.py",
             args.repo / "style-topiq-r01-training/topiq_evaluate.py",
             args.repo / "style-topiq-r01-training/topiq_data.py",
             args.repo / "preference_model/omni22/topiq.py",
             args.repo / "preference_model/omni22/new_topiq_fr.py"]
    if args.rgb_cache:
        paths.append(base / "rgb_cache.py")
    if args.variant != "post-attention":
        paths.append(base / "r03_pool.py")
    from pyiqa.archs import topiq_arch
    paths.append(Path(topiq_arch.__file__))
    versions = {name: importlib.metadata.version(name) for name in
                ("torch", "torchvision", "pyiqa", "timm", "numpy", "scipy", "Pillow")}
    device = args.torch_device
    options = ("mode", "variant", "gate_init", "seed", "epochs", "patience", "batch_size", "eval_batch_size",
               "head_lr", "precision", "plcc_weight", "plcc_queue_size", "rank_loss", "crop", "no_flip",
               "reference_rank_weight")
    return dict(schema=1, **{name: getattr(args, name) for name in options}, styles=list(STYLES), size=SIZE,
                input_sha256=digest(args.manifest), main10_sha256=MAIN10_SHA256,
                source_sha256={p.name: digest(p) for p in paths}, package_versions=versions,
                official_sha256={key: r03_model.WEIGHTS[key][1] for key in
                                 (("koniq", "kadid") if args.gate_init == "kadid" else ("koniq",))},
                init_checkpoint_sha256=digest(args.init_checkpoint) if args.init_checkpoint else None,
                device_type=device.type, device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), threads=args.threads,
                rgb_cache=bool(args.rgb_cache),
                ema_decay=EMA_DECAY, warmup_fraction=.1, warmup_start_factor=.1, optimizer="AdamW",
                weight_decay=.01, clip_grad_norm=5., smooth_l1_beta=.1, pairwise_margin=.05,
                reference_rank_margin=.02, reference_rank_fraction=.25, dev_precision="fp32",
                train_drop_last=True, queue_source="previous train updates only",
                augmentation_order="bicubic 256 square, optional synchronized light crop, synchronized flip",
                selection_score="0.5 * (macro SRCC + macro PLCC - macro RMSE)")


def initialize_model(args):
    model, groups = r03_model.make_model(args.repo, args.mode, args.variant, args.gate_init, args.seed)
    if args.init_checkpoint:
        checkpoint = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        src = checkpoint["protocol"]
        if src.get("mode") != args.mode or src.get("main10_sha256") != MAIN10_SHA256:
            raise ValueError("Warm start requires an R03 selected checkpoint for this mode and pinned labels")
        if args.variant == "mid-bridge-layer4":
            if src.get("variant") != "mid-bridge" or src.get("gate_init") != args.gate_init:
                raise ValueError("Stage B must inherit the selected mid-bridge gates and initialization label")
        elif args.variant != "mid-bridge" or src.get("variant") != "post-attention":
            raise ValueError("Supported stage transitions are post-attention to mid-bridge and mid-bridge to layer4")
        model.load_state_dict(checkpoint["model"], strict=True)
        if src["variant"] == "post-attention":
            r03_model.apply_gate_init(model, args.repo, args.gate_init, args.seed)
    return model.to(args.torch_device), groups


def wrong_reference_loss(model, groups, data, indices, inputs, rng, device):
    # Coupled geometry and dropout-free rescoring isolate the reference intervention.
    which = rng.sample(range(len(indices)), len(indices) // 4)
    wrong = torch.stack([data.wrong_reference(int(indices[i]), rng) for i in which])
    target, matched = inputs[0][which], inputs[1][which]
    model.eval()
    try:
        good = predict(model, (target, matched))
        bad = predict(model, (target, pixels(wrong, device)))
    finally:
        r03_model.set_train_mode(model, groups)
    return torch.nn.functional.relu(.02 - (good - bad)).mean()


def random_state(device):
    kind, keys, pos, gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(kind, keys.tolist(), pos, gauss, cached),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def restore_random_state(state, device):
    random.setstate(state["python"])
    kind, keys, pos, gauss, cached = state["numpy"]
    np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), pos, gauss, cached))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def train_epoch(args, epoch, data, batches, model, groups, weights, optimizer, queue, total_steps):
    device = args.torch_device
    r03_model.set_train_mode(model, groups)
    sums = torch.zeros(4, device=device, dtype=torch.float64)
    for index, (raw, labels, ids) in enumerate(batches):
        step = (epoch - 1) * len(batches) + index + 1
        factor = objective.learning_rate_factor(step, total_steps)
        for block in optimizer.param_groups:
            block["lr"] = factor * block["base_lr"]
        optimizer.zero_grad(set_to_none=True)
        before = r03_model.first_step_snapshot(model) if step == 1 else None
        inputs = [pixels(value, device) for value in raw]
        target = labels.to(device=device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.precision == "bf16"):
            pred = predict(model, inputs)
            regularizer = pred.new_zeros(())
            if args.reference_rank_weight:
                rng = random.Random(f"r03/wrong-reference/{args.seed}/{step}")
                regularizer = wrong_reference_loss(model, groups, data, ids, inputs, rng, device)
        # Reductions and ranking always use FP32, including the bf16 forward ablation.
        if pred.shape != target.shape:
            raise ValueError(f"Expected ten predicted scores per image, got {tuple(pred.shape)}")
        base, regression, ordering = objective.style_loss(pred, target, args.plcc_weight, args.rank_loss, queue)
        loss = base + args.reference_rank_weight * regularizer
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(list(weights.raw.values()), 5., error_if_nonfinite=True)
        optimizer.step()
        if before is not None:
            smoke = r03_model.verify_first_step(model, groups, before, args.gate_init, optimizer=optimizer)
            smoke.update(mode=args.mode, variant=args.variant, real_batch_size=len(target), device=str(device),
                         precision=args.precision, train_ids=[data.rows[int(i)]["id"] for i in ids],
                         input_main10_sha256=MAIN10_SHA256, loss=float(loss.detach()), preclip_grad_norm=float(norm),
                         regression=float(regression), ordering=float(ordering), reference_penalty=float(regularizer.detach()),
                         group_lr={g["name"]: g["lr"] for g in optimizer.param_groups},
                         queue_rows_before=0, train_images_decoded_online=True)
            write_json(args.output / "gradient_smoke.json", smoke)
            print(f"First full train batch: passed={smoke['passed']} loss={smoke['loss']:.6f} "
                  f"BN={smoke['frozen_bn_modules']}", flush=True)
            del before
            if not smoke["passed"]:
                raise RuntimeError("First-step gradient gate failed: " + ", ".join(smoke["violations"]))
            if args.smoke_only:
                return None
        weights.update()
        if args.rank_loss == "plcc":
            queue.append(pred.detach(), target)
        sums.add_(torch.stack((loss.detach(), regression, ordering, regularizer.detach())).to(torch.float64))
    means = (sums / len(batches)).tolist()
    return dict(zip(("loss", "smooth_l1", "ranking", "reference_penalty"), means, strict=True))


def fit(args, rows, model, groups, info, dev):
    weights = Weights(model)
    opt = optimizer_for(model, groups, args.head_lr)
    queue = objective.PredictionQueue(args.plcc_queue_size)
    trace, best, best_state = [], None, None
    path = args.output / "run_state.pt"
    if args.resume and path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["protocol"] != info:
            raise ValueError("Recovery checkpoint does not match this protocol")
        weights.load(weights.raw, saved["raw"])
        weights.load(weights.ema, saved["ema"])
        opt.load_state_dict(saved["optimizer"])
        queue.restore(saved["queue"], args.torch_device)
        trace, best, best_state = saved["trace"], saved["best"], saved["best_state"]
        restore_random_state(saved["rng"], args.torch_device)
        del saved
        print(f"Recovered epoch {len(trace)} from {path.name}", flush=True)
    steps = len(rows["train"]) // args.batch_size
    budget = args.epochs * steps
    for epoch in range(len(trace) + 1, args.epochs + 1):
        if best is not None and epoch - 1 - best["epoch"] >= args.patience:
            break
        data = Images(rows["train"], args, training=True, epoch=epoch)
        batches = loader(data, args, training=True)
        train = train_epoch(args, epoch, data, batches, model, groups, weights, opt, queue, budget)
        if args.smoke_only:
            return None
        record = dict(epoch=epoch, train=train, updates=steps, train_count=steps * args.batch_size,
                      omitted_shuffled_tail=len(data) - steps * args.batch_size,
                      last_lr={g["name"]: g["lr"] for g in opt.param_groups})
        raw, target = collect(model, dev, args.torch_device)
        with weights.use_ema():
            averaged, ema_target = collect(model, dev, args.torch_device)
        if not torch.equal(target, ema_target):
            raise ValueError("Raw/EMA dev label order differs")
        for name, pred, state in (("raw", raw, weights.raw), ("ema", averaged, weights.ema)):
            metrics = scores(pred, target)
            score = selection(metrics)
            record[name] = dict(dev=metrics, score=score)
            if score is not None and (best is None or score > best["score"]):
                best = dict(epoch=epoch, weights=name, score=score, dev=metrics)
                best_state = clone_cpu(state)
        trace.append(record)
        # Commit the optimizer, queue, EMA, selected weights and matching trace together.
        saved = dict(protocol=info, raw=weights.raw, ema=weights.ema, optimizer=opt.state_dict(), queue=queue.state,
                     rng=random_state(args.torch_device), trace=trace, best=best, best_state=best_state)
        save_state(path, saved)
        write_json(args.output / "dev_trace.json", trace)
        print(json.dumps(dict(epoch=epoch, train_loss=train["loss"], raw=record["raw"]["dev"]["macro"],
                              ema=record["ema"]["dev"]["macro"], best_epoch=best["epoch"] if best else None)),
              flush=True)
    if best is None:
        raise RuntimeError("No epoch produced ten defined dev correlations")
    weights.load(weights.raw, best_state)
    write_json(args.output / "dev_trace.json", trace)
    save_state(args.output / "best.pt", dict(model=model.state_dict(), protocol=info, selection=best))
    return best


def preference_change(matched, changed):
    delta = (matched - changed).double()
    wins, ties = delta.gt(0), delta.eq(0)
    return dict(matched_preference_win_rate=wins.double().mean().item(),
                mean_matched_minus_changed=delta.mean().item(), mean_abs_prediction_change=delta.abs().mean().item(),
                n_comparisons=delta.numel(), ties=int(ties.sum()),
                per_style={style: dict(win_rate=float(wins[:, j].double().mean()), ties=int(ties[:, j].sum()),
                                       mean_delta=float(delta[:, j].mean()))
                           for j, style in enumerate(STYLES)})


def archived_tiers(args, rows, model, matched):
    import csv
    from scipy.stats import spearmanr

    sys.path.insert(0, str(args.repo / "fr-r02"))
    from fr_pairs import FRPairs, load_pairs
    records = load_pairs(rows, archive_dir=args.repo / "fr-r02/archive")["dev"]
    pairs = FRPairs(records, args.asset_root, size=SIZE, degraded_cache=args.degraded_cache)
    pairs.verify(workers=max(1, args.workers))
    result = [[], [], []]
    content = []
    model.eval()
    with torch.inference_mode():
        for batch in loader(pairs, args):
            target = pixels(batch["target"], args.torch_device)
            for i in range(3):
                reference = pixels(batch["references"][:, i], args.torch_device)
                result[i].append(predict(model, (target, reference)).cpu())
            content.append(batch["content"])
    matched_tier, wrong, degraded = [torch.cat(p) for p in result]
    if not all(torch.isfinite(x).all() for x in (matched_tier, wrong, degraded)):
        raise FloatingPointError("Nonfinite archived-tier prediction")
    if not torch.allclose(matched, matched_tier, rtol=0, atol=2e-5):
        raise ValueError("Archived matched references do not reproduce selected dev predictions")
    content = torch.cat(content)
    tiers = ("matched", "mismatched", "degraded")
    outputs = (matched_tier, wrong, degraded)
    path = args.output / "dev_reference_tiers.csv"
    staged = path.with_suffix(".csv.part")
    proxy = {}
    for i, (name, values) in enumerate(zip(tiers, outputs)):
        corr = spearmanr(values.double().mean(1).numpy(), content[:, i].numpy()).statistic
        proxy[name] = float(corr) if math.isfinite(corr) else None
    with staged.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "group", "tier", "reference_sha256", "archived_content",
                         *["prediction_" + s for s in STYLES]))
        for i, record in enumerate(records):
            hashes = (record.matched_sha256, record.mismatched_sha256, record.degraded_png_sha256)
            for j, (name, values) in enumerate(zip(tiers, outputs)):
                writer.writerow((record.id, record.group, name, hashes[j], float(content[i, j]), *values[i].tolist()))
    staged.replace(path)
    return dict(status="complete", split="dev", n=len(records), csv_sha256=digest(path),
                matched_minus_mismatched=preference_change(matched_tier, wrong),
                matched_minus_degraded=preference_change(matched_tier, degraded),
                mean_style_prediction_vs_archived_content_srcc=proxy)


def finish(args, rows, model, dev, best, info):
    pred, target = collect(model, dev, args.torch_device)
    metrics = scores(pred, target)
    if selection(metrics) is None or abs(selection(metrics) - best["score"]) > 1e-6:
        raise RuntimeError("Selected checkpoint does not reproduce its development score")
    wrong_rows, wrong, diagnosis = None, None, None
    if args.mode == "fr":
        wrong_rows = legacy.mismatch_rows(rows["dev"])
        wrong, wrong_target = collect(model, loader(Images(wrong_rows, args), args), args.torch_device)
        if not torch.equal(target, wrong_target):
            raise ValueError("Reference permutation changed label order")
        diagnosis = preference_change(pred, wrong)
        diagnosis["metrics_against_same_preference_labels"] = scores(wrong, target)
        diagnosis["mean_matched_minus_mismatched"] = diagnosis["mean_matched_minus_changed"]
    csv_path = args.output / "dev_predictions.csv"
    legacy.save_predictions(csv_path, rows["dev"], pred, args.mode, args.variant, wrong_rows, wrong)
    report = dict(mode=args.mode, variant=args.variant, seed=args.seed, protocol=info, dev=metrics,
                  ref_mismatch=diagnosis, selection=best, gradient_smoke=json.loads(
                      (args.output / "gradient_smoke.json").read_bytes()),
                  dev_predictions_sha256=digest(csv_path), checkpoint_sha256=digest(args.output / "best.pt"),
                  dev_reference_tiers=dict(status="not_applicable" if args.mode == "nr" else "deferred"))
    report_path = args.output / "dev_report.json"
    # Core scoring is already durable if restoring a degraded PNG requires a retry.
    write_json(report_path, report)
    if args.mode == "fr" and not args.no_dev_tiers:
        try:
            report["dev_reference_tiers"] = archived_tiers(args, rows, model, pred)
        except Exception as exc:
            report["dev_reference_tiers"] = dict(status="error", error=f"{type(exc).__name__}: {exc}")
            write_json(report_path, report)
            raise
        write_json(report_path, report)
    print(json.dumps(dict(status="complete", mode=args.mode, variant=args.variant, seed=args.seed,
                          selection=best["weights"], epoch=best["epoch"], dev=metrics["macro"],
                          reference_tiers=report["dev_reference_tiers"]["status"])), flush=True)


def run(args):
    for key in ("repo", "asset_root", "manifest"):
        setattr(args, key, getattr(args, key).resolve(strict=True))
    load_libraries(args.repo)
    args.torch_device = torch.device(args.device)
    if args.torch_device.type not in ("cuda", "cpu"):
        raise ValueError("Supported devices are cuda[:n] and cpu")
    if args.torch_device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested and is unavailable")
        torch.cuda.set_device(args.torch_device.index if args.torch_device.index is not None else 0)
        if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise ValueError("Selected GPU does not support bf16")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    legacy.seed_everything(args.seed, args.torch_device)
    info = protocol(args)
    config = args.output / "protocol.json"
    if config.exists():
        if not args.resume:
            raise FileExistsError("This run already has a protocol. Use --resume or a new --output")
        if json.loads(config.read_bytes()) != info:
            raise ValueError("Run protocol differs; use the original configuration or a new output directory")
    elif any((args.output / p).exists() for p in ("best.pt", "run_state.pt", "dev_report.json")):
        raise ValueError("Existing model artifacts have no matching run protocol")
    else:
        write_json(config, info)
    report_path = args.output / "dev_report.json"
    if args.resume and report_path.is_file():
        report = json.loads(report_path.read_bytes())
        if (report["protocol"] != info or digest(args.output / "best.pt") != report["checkpoint_sha256"]
                or digest(args.output / "dev_predictions.csv") != report["dev_predictions_sha256"]):
            raise ValueError("Completed run has inconsistent artifact hashes")
        status = report["dev_reference_tiers"]["status"]
        if status == "complete" and digest(args.output / "dev_reference_tiers.csv") != report["dev_reference_tiers"]["csv_sha256"]:
            raise ValueError("Archived tier predictions differ from the report")
        if args.mode == "nr" or status == "complete" or (status == "deferred" and args.no_dev_tiers):
            print(f"Completed run verified in {args.output}", flush=True)
            return
    rows = load_manifest(args.manifest, args.asset_root, args.mode)
    model, groups = initialize_model(args)
    dev = loader(Images(rows["dev"], args), args)
    if args.resume and report_path.is_file():
        saved = torch.load(args.output / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"], strict=True)
        best = saved["selection"]
        del saved
    else:
        best = fit(args, rows, model, groups, info, dev)
    if best is not None:
        finish(args, rows, model, dev, best, info)


def main():
    args = arguments()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("ab") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another trainer owns {args.output}") from None
        run(args)


if __name__ == "__main__":
    main()
