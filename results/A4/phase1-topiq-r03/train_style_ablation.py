"""Phase 1.3 Style-TOPIQ training. Vary geometry, auxiliary labels or scoring head independently."""
import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F

import prepare_inputs
from restore_assets import MANIFEST_SHA
import r03_model
import r03_objective as loss_v1
import train_style_r03 as core


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    p.add_argument("--size", type=int, choices=(256, 384), default=256)
    p.add_argument("--resize-mode", choices=("square", "short-side"), default="square")
    p.add_argument("--aux12", action="store_true", help="train on 10 adjusted main + 12 raw auxiliary profiles")
    p.add_argument("--head", choices=("narrow", "wide", "query"), default="narrow")
    p.add_argument("--inverse-variance", action="store_true", help="SmoothL1 profile weights proportional to std^-0.5")
    p.add_argument("--label-noise", type=float, choices=(0, .015), default=0.)
    extra, rest = p.parse_known_args(argv)
    if "-h" in rest or "--help" in rest:
        p.print_help()
        print("\nShared training options:")
    args = core.arguments(rest)
    for key, value in vars(extra).items():
        setattr(args, key, value)
    if args.rgb_cache and (args.size != 256 or args.resize_mode != "square"):
        p.error("--rgb-cache contains 256px square pixels; other geometries require original PNGs")
    return args


def checked_roster(manifest):
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA:
        raise ValueError("Phase 1.3 requires the byte-pinned A4 main/aux manifest")
    payload = json.loads(raw)
    rows = payload["splits"]
    if (tuple(payload["auxiliary_styles"]) != prepare_inputs.AUX or set(rows) != {"train", "dev"}
            or len(rows["train"]) != 1529 or len(rows["dev"]) != 429
            or any("aux_scores" in row for row in rows["dev"])):
        raise ValueError("Expected train-only auxiliary supervision and the original dev roster")
    y = np.array([row["scores"] + row["aux_scores"] for row in rows["train"]], dtype=np.float64)
    if y.shape != (1529, 22) or not np.isfinite(y).all() or not ((y >= 0) & (y <= 1)).all():
        raise ValueError("Invalid 22-profile train labels")
    return y


def target_frame(image, size, geometry):
    if geometry == "square":
        return size, size
    scale = size / min(image.size)
    return tuple(round(dim * scale) for dim in image.size)


def edge_pad(image, width, height):
    w, h = image.size
    if (w, h) == (width, height):
        return image
    left, top = (width - w) // 2, (height - h) // 2
    array = np.pad(np.asarray(image), ((top, height - h - top), (left, width - w - left), (0, 0)), mode="edge")
    return Image.fromarray(array)


def read_rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def image_in_frame(image, frame, geometry, transform):
    w, h = frame
    if geometry == "short-side":
        # The same target frame is used for the matched, wrong and degraded
        # reference. Contain handles rare mismatched native aspect ratios.
        image = edge_pad(ImageOps.contain(image, frame, Image.Resampling.BICUBIC), w, h)
    else:
        image = image.resize(frame, Image.Resampling.BICUBIC)
    flip, scaled_crop = transform
    if scaled_crop is not None:
        x0, y0, x1, y1 = scaled_crop
        box = (round(w*x0/256), round(h*y0/256), round(w*x1/256), round(h*y1/256))
        image = image.crop(box).resize(frame, Image.Resampling.BICUBIC)
    if flip:
        image = ImageOps.mirror(image)
    if geometry == "short-side":
        # Keep every original content pixel's aspect. At most 31 border pixels
        # align each dimension with ResNet stride 32 and its disjoint pool bins.
        image = edge_pad(image, math.ceil(w/32)*32, math.ceil(h/32)*32)
    return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)


class Images(core.Images):
    def __init__(self, rows, args, training=False, epoch=0):
        super().__init__(rows, args, training, epoch)
        self.size, self.geometry = args.size, args.resize_mode
        self.use_aux, self.noise = training and args.aux12, args.label_noise if training else 0.

    def __getitem__(self, i):
        row = self.rows[i]
        transform = self.transform(i)
        if self.cache_path:
            inputs = super().__getitem__(i)[0]
        else:
            target = read_rgb(self.root / row["target_path"])
            frame = target_frame(target, self.size, self.geometry)
            inputs = (image_in_frame(target, frame, self.geometry, transform),)
            if self.mode == "fr":
                ref = read_rgb(self.root / row["reference_path"])
                inputs += (image_in_frame(ref, frame, self.geometry, transform),)
        values = np.array(row["scores"] + (row["aux_scores"] if self.use_aux else []), dtype=np.float32)
        if self.noise:
            rng = np.random.default_rng([self.seed, self.epoch, i])
            values = np.clip(values + rng.normal(0., self.noise, values.shape).astype(np.float32), 0., 1.)
        return inputs, torch.from_numpy(values), i

    def negative(self, anchor_index, rng):
        if self.cache_path:
            return super().wrong_reference(anchor_index, rng)
        anchor = self.rows[anchor_index]
        for _ in range(len(self.rows)):
            other = self.rows[rng.randrange(len(self.rows))]
            if (anchor["group"] != other["group"]
                    and other["reference_sha256"] not in (anchor["reference_sha256"], anchor["target_sha256"])):
                frame = target_frame(read_rgb(self.root / anchor["target_path"]), self.size, self.geometry)
                ref = read_rgb(self.root / other["reference_path"])
                return image_in_frame(ref, frame, self.geometry, self.transform(anchor_index))
        raise RuntimeError(f"No train-only cross-source reference for {anchor['id']}")


def pack(values):
    values = list(values)
    return torch.stack(values) if all(x.shape == values[0].shape for x in values) else values


def batch_rows(rows):
    inputs, labels, indices = zip(*rows)
    return tuple(pack(x) for x in zip(*inputs)), torch.stack(labels), torch.tensor(indices)


def pixels(batch, device):
    if isinstance(batch, list):
        return [core.pixels(x, device) for x in batch]
    return core.pixels(batch, device)


def predict(model, inputs):
    if torch.is_tensor(inputs[0]):
        return core.predict(model, inputs)
    bins = defaultdict(list)
    for i, x in enumerate(inputs[0]):
        bins[tuple(x.shape)].append(i)
    outputs, order = [], []
    for indices in bins.values():
        chunk = [torch.stack([column[j] for j in indices]) for column in inputs]
        outputs.append(core.predict(model, chunk))
        order.extend(indices)
    order = torch.tensor(order, device=outputs[0].device)
    return torch.cat(outputs).index_select(0, torch.argsort(order))


def wrong_reference_loss(model, groups, data, indices, inputs, rng, device):
    which = rng.sample(range(len(indices)), len(indices)//4)
    target = pack(inputs[0][i] for i in which)
    matched = pack(inputs[1][i] for i in which)
    wrong = pixels(pack(data.negative(int(indices[i]), rng) for i in which), device)
    model.eval()
    try:
        return F.relu(.02 - (predict(model, (target, matched)) - predict(model, (target, wrong)))).mean()
    finally:
        r03_model.set_train_mode(model, groups)


class ProfileMLP(nn.Sequential):
    def forward(self, features):
        out = super().forward(features)
        return out if self.training else out[:, :10]


class QueryScores(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.queries = nn.Parameter(torch.empty(count, 256))
        self.attention = nn.MultiheadAttention(256, 8, dropout=0, batch_first=False)
        self.readout = nn.Parameter(torch.empty(count, 256))
        self.bias = nn.Parameter(torch.zeros(count))
        nn.init.normal_(self.queries, std=.02)
        nn.init.uniform_(self.readout, -1/16, 1/16)

    def forward(self, tokens):
        n = len(self.queries) if self.training else 10
        queries = self.queries[:n, None, :].expand(-1, tokens.shape[1], -1)
        features = self.attention(queries, tokens, tokens, need_weights=True)[0]
        return ((features * self.readout[:n, None]).sum(-1) + self.bias[:n, None]).T


class ScoredTokens(nn.Module):
    def __init__(self, encoder, head):
        super().__init__()
        self.encoder, self.readout = encoder, head

    def forward(self, tokens):
        # CFANet calls mean(dim=0) next. A singleton dimension preserves the
        # learned per-profile token pooling without duplicating CFANet's forward.
        return self.readout(self.encoder(tokens)).unsqueeze(0)


def attach_head(model, groups, kind, count, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if kind == "query":
            head = QueryScores(count)
            model.attn_pool = ScoredTokens(model.attn_pool, head)
            model.score_linear = nn.Identity()
        elif kind == "wide":
            head = ProfileMLP(nn.LayerNorm(256), nn.Linear(256, 256), nn.GELU(),
                              nn.Dropout(.15), nn.Linear(256, count))
            model.score_linear = head
        else:
            layers = list(model.score_linear.children())
            if count != layers[-1].out_features:
                original = layers[-1]
                layers[-1] = nn.Linear(original.in_features, count)
                with torch.no_grad():
                    layers[-1].weight[:10].copy_(original.weight)
                    layers[-1].bias[:10].copy_(original.bias)
            head = ProfileMLP(*layers)
            model.score_linear = head
    groups["head"] = head
    r03_model.set_train_mode(model, groups)


def checkpoint_parts(state, kind):
    trunk, head = {}, {}
    for key, value in state.items():
        if key.startswith("score_linear."):
            head[key.removeprefix("score_linear.")] = value
        elif key.startswith("attn_pool.readout.") and kind == "query":
            head[key.removeprefix("attn_pool.readout.")] = value
        else:
            name = key.replace("attn_pool.encoder.", "attn_pool.", 1) if kind == "query" else key
            if name in trunk:
                raise ValueError(f"Duplicated checkpoint tensor: {name}")
            trunk[name] = value
    return trunk, head


def build_model(args):
    model, groups = r03_model.make_model(args.repo, args.mode, args.variant, args.gate_init, args.seed)
    source_kind, source_head = None, {}
    if args.init_checkpoint:
        report_path = args.init_checkpoint.with_name("dev_report.json")
        if report_path.is_file() and json.loads(report_path.read_bytes())["checkpoint_sha256"] != core.digest(args.init_checkpoint):
            raise ValueError("Parent checkpoint differs from its selected dev report")
        saved = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        if not math.isfinite(saved["selection"]["score"]):
            raise ValueError("Parent checkpoint has no finite selected dev score")
        p = saved["protocol"]
        if (p.get("mode"), p.get("variant"), p.get("gate_init"), p.get("main10_sha256")) != (
                args.mode, args.variant, args.gate_init, core.MAIN10_SHA256):
            raise ValueError("Phase 1.3 keeps its selected parent's mode, trainable groups, gates and main labels")
        source_kind = p.get("ablation", {}).get("head", "narrow")
        trunk, source_head = checkpoint_parts(saved["model"], source_kind)
        result = model.load_state_dict(trunk, strict=False)
        if result.unexpected_keys or set(result.missing_keys) != {"score_linear."+k for k in model.score_linear.state_dict()}:
            raise ValueError("Parent checkpoint does not exactly cover the CFANet trunk")
    attach_head(model, groups, args.head, 22 if args.aux12 else 10, args.seed)
    if source_kind == args.head:
        module = groups["head"]
        weights = module.state_dict()
        if weights.keys() != source_head.keys():
            raise ValueError("Parent scoring-head parameters differ")
        for k, value in source_head.items():
            current = weights[k]
            if value.shape == current.shape:
                current.copy_(value)
            elif (current.ndim == value.ndim and {current.shape[0], value.shape[0]} == {10, 22}
                  and current.shape[1:] == value.shape[1:]):
                current[:10].copy_(value[:10])
            else:
                raise ValueError(f"Parent scoring-head tensor shape mismatch: {k}")
        module.load_state_dict(weights, strict=True)
    return model.to(args.torch_device), groups


def load_selected(repo, checkpoint, expected_sha256, device="cpu"):
    """Reconstruct a selected model for ten-profile inference using its SHA receipt."""
    repo, checkpoint = Path(repo).resolve(strict=True), Path(checkpoint)
    if core.digest(checkpoint) != expected_sha256:
        raise ValueError("Selected ablation checkpoint SHA-256 mismatch")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    p = saved["protocol"]
    if p["main10_sha256"] != core.MAIN10_SHA256 or tuple(p["styles"]) != prepare_inputs.MAIN:
        raise ValueError("Selected checkpoint uses a different profile order or labels")
    controls = p["ablation"]
    options = SimpleNamespace(repo=repo, mode=p["mode"], variant=p["variant"], gate_init=p["gate_init"],
                              seed=p["seed"], head=controls["head"], aux12=controls["aux12"], init_checkpoint=None,
                              torch_device=torch.device(device))
    model, _ = build_model(options)
    model.load_state_dict(saved["model"], strict=True)
    return model.eval(), p


def inference_inputs(target_path, reference_path, protocol, device="cpu"):
    """Prepare a single image or full-reference pair with the selected eval geometry."""
    controls = protocol["ablation"]
    if (protocol["mode"] == "fr") != (reference_path is not None):
        raise ValueError("Reference presence must match the selected model mode")
    images = [read_rgb(target_path)]
    if reference_path is not None:
        images.append(read_rgb(reference_path))
    frame = target_frame(images[0], controls["size"], controls["resize_mode"])
    return tuple(image_in_frame(im, frame, controls["resize_mode"], (False, None)).unsqueeze(0)
                 .to(device=device, dtype=torch.float32).div_(255.) for im in images)


class ProfileQueue(loss_v1.PredictionQueue):
    def __init__(self, capacity, columns):
        super().__init__(capacity)
        self.columns = columns

    def restore(self, state, device):
        if state is not None:
            p, y = state
            if p.shape != y.shape or p.ndim != 2 or p.shape[1] != self.columns or not 0 < len(p) <= self.capacity:
                raise ValueError("Recovery queue does not match the trained profile count")
            self.state = tuple(x.detach().to(device=device, dtype=torch.float32) for x in state)


class Objective:
    learning_rate_factor = staticmethod(loss_v1.learning_rate_factor)

    def __init__(self, args, clean_train):
        self.aux = args.aux12
        self.inverse = args.inverse_variance
        self.columns = 22 if self.aux else 10
        self.std = clean_train.std(axis=0)[:self.columns]
        if not (self.std > 0).all():
            raise ValueError("A train profile has zero variance")
        weights = self.std ** -.5 if self.inverse else np.ones_like(self.std)
        weights[:10] /= weights[:10].mean()
        if self.aux:
            weights[10:] /= weights[10:].mean()
        self.column_weights = torch.tensor(weights, dtype=torch.float32)

    def PredictionQueue(self, capacity):
        return ProfileQueue(capacity, self.columns)

    def style_loss(self, prediction, target, weight, rank_loss, queue):
        if not self.inverse and not self.aux:
            return loss_v1.style_loss(prediction, target, weight, rank_loss, queue)
        p, y = prediction.float(), target.float()
        reg = F.smooth_l1_loss(p, y, beta=.1, reduction="none").mean(0) * self.column_weights.to(p)
        if rank_loss == "plcc":
            pred_rank, target_rank = queue.with_batch(p, y)
            ordering = loss_v1.correlation_loss
        elif rank_loss == "pairwise":
            pred_rank, target_rank, ordering = p, y, loss_v1.pairwise_loss
        else:
            raise ValueError(f"Unknown ordering objective {rank_loss}")
        regression = reg[:10].mean()
        corr = ordering(pred_rank[:, :10], target_rank[:, :10])
        if self.aux:
            regression = regression + .25 * reg[10:].mean()
            corr = corr + .25 * ordering(pred_rank[:, 10:], target_rank[:, 10:])
        return regression + weight*corr, regression.detach(), corr.detach()


class AuditedModel:
    def __init__(self, args):
        self.args = args

    def __getattr__(self, name):
        return getattr(r03_model, name)

    def first_step_snapshot(self, model):
        snapshot = r03_model.first_step_snapshot(model)
        shapes = []
        def capture(module, inputs):
            shapes.append(list(inputs[0].shape))
        snapshot["hooks"].append(model.semantic_model.register_forward_pre_hook(capture))
        snapshot["phase13_image_shapes"] = shapes
        return snapshot

    def verify_first_step(self, model, groups, before, gate_init, optimizer=None):
        report = r03_model.verify_first_step(model, groups, before, gate_init, optimizer=optimizer)
        head = groups["head"]
        outputs = {"readout": head.readout, "queries": head.queries} if self.args.head == "query" else {
            "readout": head[-1].weight}
        names = {id(p): n for n, p in model.named_parameters()}
        changes = {}
        for name, param in outputs.items():
            initial = before["parameters"][names[id(param)]]
            delta = param.detach().cpu().ne(initial)
            grad = param.grad.detach().cpu() if param.grad is not None else torch.zeros_like(initial)
            changed = (delta & grad.ne(0)).reshape(len(param), -1).any(1).tolist()
            changes[name] = changed
            if not all(changed):
                report["violations"].append(f"Some {name} profile rows had no gradient-backed update")
        shapes = before["phase13_image_shapes"]
        if (not shapes or any(c != 3 or min(h, w) != self.args.size or h % 32 or w % 32
                or (self.args.resize_mode == "square" and h != w) for _, c, h, w in shapes)):
            report["violations"].append("The backbone received an unexpected image resolution")
        report.update(passed=not report["violations"], train_profile_count=22 if self.args.aux12 else 10,
                      public_dev_profile_count=10, output_row_gradient_backed_updates=changes,
                      backbone_input_shapes=shapes, geometry=self.args.resize_mode, size=self.args.size,
                      head_kind=self.args.head)
        return report


class TierImages:
    """Use the same target-frame transform for all three previously SHA-verified references."""
    def __init__(self, verified, args):
        if not verified.verified:
            raise ValueError("Archived tiers have not been verified")
        self.data, self.size = verified, args.size

    def __len__(self):
        return len(self.data.records)

    def __getitem__(self, index):
        from fr_pairs import degrade
        r = self.data.records[index]
        target = read_rgb(self.data.assets[r.target_path][0])
        matched = read_rgb(self.data.assets[r.matched_path][0])
        wrong = read_rgb(self.data.assets[r.mismatched_path][0])
        degraded = (read_rgb(self.data.cached_path(r)) if self.data.degraded_cache else
                    degrade(matched, r.id, r.degraded_variant))
        frame = target_frame(target, self.size, "short-side")
        images = [image_in_frame(x, frame, "short-side", (False, None)) for x in (target, matched, wrong, degraded)]
        return images, torch.tensor(r.content, dtype=torch.float32)


class ReferenceColumns:
    """Allow the shared archived scorer's references[:, tier] access with ragged geometry."""
    def __init__(self, columns):
        self.columns = columns

    def __getitem__(self, key):
        rows, tier = key
        if rows != slice(None):
            raise IndexError("The archived evaluator requests complete reference columns")
        return self.columns[tier]


def tier_batch(rows):
    images, content = zip(*rows)
    target, *refs = [pack(column) for column in zip(*images)]
    return dict(target=target, references=ReferenceColumns(refs), content=torch.stack(content))


def data_loader(dataset, args, training=False):
    collate = None
    if isinstance(dataset, Images):
        collate = batch_rows
    elif args.resize_mode == "short-side":
        dataset, collate = TierImages(dataset, args), tier_batch
    # Use the same sampler, full physical batches, worker seeding and epoch
    # shuffling as Phases 1.1–1.2. Only per-shape collation changes.
    batches = core.loader(dataset, args, training=training)
    if collate:
        batches.collate_fn = collate
    return batches


def runtime(args):
    """Bind geometry/head/loss adapters to a private instance of the audited trainer.

    Its unchanged run/fit/train_epoch retain checks on ownership, restart hashes,
    gradients, BN buffers, live/EMA selection and final checkpoint playback.
    A separate namespace keeps the canonical trainer usable in this process.
    """
    spec = importlib.util.spec_from_file_location("_a4_phase13_runtime", core.__file__)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    clean = checked_roster(args.manifest)
    objective = Objective(args, clean)
    engine_load = engine.load_libraries
    original_protocol, original_finish = engine.protocol, engine.finish

    def load(repo):
        core.load_libraries(repo)
        engine_load(repo)
        engine.objective = objective
        engine.r03_model = AuditedModel(args)

    def protocol(a):
        info = original_protocol(a)
        info["source_sha256"]["train_style_ablation.py"] = core.digest(Path(__file__))
        info["ablation"] = dict(
            head=a.head, aux12=a.aux12, train_columns=22 if a.aux12 else 10, dev_columns=10,
            auxiliary_styles=list(prepare_inputs.AUX) if a.aux12 else [], auxiliary_loss_weight=.25 if a.aux12 else 0.,
            size=a.size, resize_mode=a.resize_mode, inverse_variance=a.inverse_variance,
            train_std=objective.std.tolist(), loss_profile_weights=objective.column_weights.tolist(),
            label_noise_sigma=a.label_noise, weak_profiles=["Ghibli", "Origami", "3D_Chibi"],
            short_side_alignment="preserve aspect; fit reference in target frame; edge-pad to stride 32",
            batching="shuffle full batch, forward exact matching tensor shapes, concatenate before loss")
        info["augmentation_order"] = "apply selected geometry, synchronized light crop and flip, optional stride padding"
        return info

    def finish(a, rows, model, dev, best, info):
        original_finish(a, rows, model, dev, best, info)
        p = a.output / "dev_report.json"
        report = json.loads(p.read_bytes())
        per_style = report["dev"]["per_style"]
        report["weak_profiles"] = {s: per_style[s] for s in info["ablation"]["weak_profiles"]}
        core.write_json(p, report)

    engine.arguments = lambda: args
    engine.SIZE = args.size
    engine.load_libraries, engine.protocol, engine.initialize_model = load, protocol, build_model
    engine.Images, engine.loader, engine.pixels = Images, data_loader, pixels
    engine.predict, engine.wrong_reference_loss, engine.finish = predict, wrong_reference_loss, finish
    return engine


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    options = arguments(sys.argv[1:])
    runtime(options).main()
