"""Fit and freeze an FR content axis on pinned Omni train/dev feature panels.

fit --train-features train_features.npz --dev-features dev_features.npz
    --base-run results-r01/fr-transfer-nr-post-attention --output runs/fr-content
For spatial distillation also pass --teacher spatial. For repeated trials pass
--seeds 20261120 20261121 20261122. legacy-check evaluates archived R02 output.
"""
import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.stats import rankdata
from torch import nn
from torch.nn import functional as F

from compare_runs import HERE, LEGACY, RATINGS_FILE, REPO, load_run, read_labels
from train_style_r03 import MAIN10_SHA256, canonical_bytes

sys.path.insert(0, str(REPO / "fr-r02"))
from fr_pairs import ARCHIVE_ROOT, ARCHIVE_SHA256, load_pairs
from fr_eval import REFERENCE_FIELDS, read_predictions as read_tier_scores, scalar_metrics
from topiq_data import STYLES
from topiq_evaluate import column_correlations, metrics, prediction_matrix


CORE = ("matched", "mismatched", "degraded")
TIERS = {"train": CORE + ("crop85", "crop70", "crop50", "shift10", "swap25", "erase25"),
         "dev": CORE + ("crop80",)}
KONIQ_SHA = "9a73138beb3748dd6a83365610ac88fa1cd53225342c77fc9ed44a3be461354c"
SCHEMA = "fr-r03-content-1"
ARCHIVED_BASE = REPO / "results-r01/fr-transfer-nr-post-attention"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_file(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def reference_hash(record, tier):
    if tier == "mismatched":
        return record.mismatched_sha256
    if tier == "degraded":
        return record.degraded_png_sha256
    return record.matched_sha256


def archive_index(pairs):
    return {r.id: dict(zip(REFERENCE_FIELDS, [reference_hash(r, t) for t in CORE], strict=True)) for r in pairs}


def inputs(args):
    ids, groups, labels, manifest_sha = read_labels(args.manifest, args.ratings)
    rows = json.loads(args.manifest.read_bytes())["splits"]
    fields = ("id", "group", "author_style", "target_path", "reference_path",
              "target_sha256", "reference_sha256", "scores")
    rows = {s: sorted(v, key=lambda x: x["id"]) for s, v in rows.items()}
    pin = {s: [{k: r[k] for k in fields} for r in rr] for s, rr in rows.items()}
    if hashlib.sha256(canonical_bytes(pin)).hexdigest() != MAIN10_SHA256:
        raise ValueError("Train/dev groups, images or main-ten labels differ from the pinned manifest")
    pairs = load_pairs(rows, args.archive)
    if set(r.group for r in pairs["train"]) & set(groups):
        raise ValueError("Training and development source groups overlap")
    run = load_run(args.base_run, "fr", ids, labels, manifest_sha)
    path = args.base_run / "dev_predictions.csv" if args.base_run.is_dir() else args.base_run
    raw = path.read_bytes()
    wrong, _ = prediction_matrix(path, raw, ids, baseline=run.info["variant"] == "frozen-v1",
                                 mismatch_rows={r["id"]: r for r in rows["dev"]})
    with path.open(encoding="utf-8-sig", newline="") as f:
        source_map = {r["image_id"]: r["mismatch_reference_id"] for r in csv.DictReader(f)}
    if any(source_map[r.id] != r.mismatched_id for r in pairs["dev"]):
        raise ValueError("Style base and archived feature panel use different wrong references")
    raw_style = np.stack((run.predictions, wrong), axis=1)
    extra = path.with_name("dev_reference_tiers.csv")
    expected_sha = json.loads(path.with_name("dev_report.json").read_bytes()).get("dev_reference_tiers", {}).get("csv_sha256")
    if run.info["predictions_sha256"] == "748ceb149fa594b5c5165d3ede6f0f642309773007b0ab3f37167b42e51f46a8":
        extra = REPO / "results-fr-r02/fit/original.csv"
        expected_sha = "5e85bb53f952b80e0ede2c36d1649eff474daa3631b64449179aef0883123ff3"
    if expected_sha and extra.is_file():
        tiers, _, found_sha = read_tier_scores(extra, ids, archive_index(pairs["dev"]))
        if found_sha != expected_sha or not np.allclose(tiers[:2].transpose(1, 0, 2), raw_style, rtol=0, atol=2e-5):
            raise ValueError("Archived style control outputs do not reproduce the frozen base")
        raw_style = np.concatenate((raw_style, tiers[2, :, None]), axis=1)
        run.info["three_tier_style_sha256"] = found_sha
    return rows, pairs, labels, raw_style, run.info, manifest_sha


@dataclass
class Panel:
    x: torch.Tensor
    y: torch.Tensor
    mask: torch.Tensor
    archive: np.ndarray
    names: list
    provenance: dict


def read_panel(path, split, rows, pairs, manifest_sha, feature_kind, teacher, *, inspect_preview=False):
    tiers = TIERS[split]
    need = [(r.id, t) for r in pairs for t in tiers]
    shape = (len(pairs), len(tiers))
    with np.load(path, allow_pickle=False) as panel:
        protocol = json.loads(str(panel["protocol_json"].item()))
        backbone = protocol["backbone"]
        if (protocol["schema"] != 1 or protocol["split"] != split or protocol["sample_count"] != len(pairs)
                or (not inspect_preview and protocol["complete_split"] is not True)
                or protocol["manifest_sha256"] != manifest_sha or backbone["sha256"] != KONIQ_SHA):
            raise ValueError(f"Incompatible or partial {split} feature extraction")
        arch_sha = protocol["archive_sha256"]
        for name in (split + "_pairs.csv", "content_calibration.json"):
            if arch_sha[name] != ARCHIVE_SHA256[name]:
                raise ValueError(f"{split} extraction used a different archived reference panel")
        keys = list(zip(panel["id"].tolist(), panel["tier"].tolist(), strict=True))
        by_key = {k: i for i, k in enumerate(keys)}
        if len(keys) != len(need) or set(by_key) != set(need):
            raise ValueError(f"Expected each canonical {split} ID and reference tier once")
        ix = np.asarray([by_key[k] for k in need])
        for key, values in {
            "group": [r.group for r in pairs for _ in tiers],
            "author_style": [r["author_style"] for r in rows for _ in tiers],
            "target_sha256": [r.target_sha256 for r in pairs for _ in tiers],
            "ref_sha256": [reference_hash(r, t) for r in pairs for t in tiers],
        }.items():
            if not np.array_equal(panel[key][ix], values):
                raise ValueError(f"{split} ID-aligned {key} mismatch")
        for key in ("target_pixels_sha256", "ref_pixels_sha256"):
            pixel_sha = panel[key][ix].reshape(shape)
            if any(len(s) != 64 or any(c not in "0123456789abcdef" for c in s) for s in pixel_sha.flat):
                raise ValueError(f"Invalid pixel digests in {split} {key}")
            fixed = pixel_sha[:, :3] if key.startswith("target") else pixel_sha[:, [0, *range(3, len(tiers))]]
            if not np.all(fixed == fixed[:, :1]):
                raise ValueError(f"Control altered the fixed side of a pair in {split} {key}")
        archive = panel["archived_c"][ix].astype(float).reshape(shape)
        mask = panel["archive_mask"][ix].reshape(shape)
        expected = np.asarray([r.content for r in pairs])
        if (not np.all(mask[:, :3]) or np.any(mask[:, 3:]) or not np.isnan(archive[:, 3:]).all()
                or not np.allclose(archive[:, :3], expected, rtol=0, atol=1e-6)):
            raise ValueError(f"Archived content targets or availability disagrees with {split} pair table")
        archive[:, :3] = expected
        if teacher == "archive":
            y = archive.copy()
        else:
            raw = np.stack([panel[k][ix] for k in ("dino_cls", "dino_patch4x4_mean", "dino_patch_p20")])
            mix = panel["dino_mix"][ix].astype(float)
            if (not protocol.get("dino_sha256") or not np.isfinite(raw).all() or (np.abs(raw) > 1.00001).any()
                    or not np.allclose(mix, .5*raw[0] + .35*raw[1] + .15*raw[2], rtol=0, atol=2e-6)):
                raise ValueError(f"Invalid DINO spatial teacher in {split}")
            y = ((mix.clip(-1, 1) + 1) / 2).reshape(shape)
        names = panel["feature_names_" + feature_kind].tolist()
        x = panel["features_" + feature_kind][ix].astype(np.float32)
        if (x.shape != (len(need), len(names)) or len(names) != {"f0": 35, "f1": 129}[feature_kind]
                or len(names) != len(set(names)) or
                not np.isfinite(x).all()):
            raise ValueError(f"Invalid {split} features")
    return Panel(torch.from_numpy(x.reshape(*shape, -1)), torch.tensor(np.nan_to_num(y), dtype=torch.float32),
                 torch.from_numpy(np.isfinite(y)), archive, names,
                 {"sha256": digest(path), "protocol": protocol})


class ContentHead(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("scale", torch.ones(dim))
        self.register_buffer("anchors", torch.zeros(len(STYLES)))
        self.register_buffer("alphas", torch.zeros(len(STYLES)))
        self.regressor = nn.Sequential(nn.Linear(dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
                                       nn.Dropout(.15), nn.Linear(hidden, 1))

    def forward(self, features):
        return self.regressor((features - self.mean) / self.scale).squeeze(-1).sigmoid()


def hinge(raw, content, anchors, alphas):
    penalty = alphas * (anchors - content.unsqueeze(-1)).clamp_min(0)
    # Preserve boundary and unpenalized scores bit-for-bit, including tied base predictions.
    return torch.where((penalty == 0) | (raw == 0) | (raw == 1), raw,
                       (torch.logit(raw) - penalty).sigmoid())


@torch.inference_mode()
def score_axes(head, features, raw_style, *, with_joint=False):
    """Always expose the frozen base's pure style and the separately predicted content."""
    if head.training:
        raise ValueError("Set the fitted content head to eval() for scoring")
    content = head(features)
    if raw_style.shape != (*content.shape, len(STYLES)):
        raise ValueError("Expected ten base preference scores per feature vector")
    out = {"style_score": raw_style, "content_score": content}
    if with_joint:
        out["joint_score"] = hinge(raw_style, content, head.anchors, head.alphas)
    return out


def strict(a, b):
    return {"wins": int((a > b).sum()), "ties": int((a == b).sum()), "n": a.size,
            "win_rate": float((a > b).mean()), "mean_difference": float((a - b).mean())}


def content_by_author(rows, content, archive):
    styles = np.asarray([r["author_style"] for r in rows])
    report = {}
    for style in sorted(set(styles)):
        ix = styles == style
        report[style] = {"n": int(ix.sum()), "matched_content_mean": float(content[ix, 0].mean()),
                         "matched_archive_mean": float(archive[ix, 0].mean()),
                         "matched_gt_degraded": strict(content[ix, 0], content[ix, 2]),
                         "degraded_archive_srcc": scalar_metrics(content[ix, 2], archive[ix, 2])["srcc"]}
    return report


def summary(pred, dev):
    """Selection metrics, computed on the development panel and its declared regression teacher."""
    deg = scalar_metrics(pred[:, 2], dev.archive[:, 2])["srcc"]
    target = dev.y[:, 0].numpy()
    matched_rmse = float(np.sqrt(np.mean((pred[:, 0] - target) ** 2)))
    crop = strict(pred[:, 0], pred[:, 3])["win_rate"]
    return {"degraded_archive_srcc": deg, "crop80_win_rate": crop, "matched_teacher_rmse": matched_rmse,
            "selection_score": None if deg is None else (deg + crop - matched_rmse) / 3}


def fit_one(train, dev, args, seed):
    torch.manual_seed(seed)
    head = ContentHead(len(train.names), args.hidden)
    head.mean.copy_(train.x.mean((0, 1)))
    head.scale.copy_(train.x.flatten(0, 1).std(0, unbiased=False).clamp_min(1e-4))
    head.to(args.device)
    tx, ty, valid = (v.to(args.device) for v in (train.x, train.y, train.mask))
    dx = dev.x.to(args.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.learning_rate, weight_decay=.01)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    generator = torch.Generator().manual_seed(seed)
    trace, best, state = [], None, None
    for epoch in range(1, args.epochs + 1):
        head.train()
        total = 0.
        for ids in torch.randperm(len(tx), generator=generator).split(args.batch_size):
            ids = ids.to(args.device)
            p = head(tx[ids])
            mask = valid[ids]
            regression = F.smooth_l1_loss(p[mask], ty[ids][mask], beta=.1)
            ranks = (F.relu(.20 - p[:, 0] + p[:, 1]).mean(),
                     F.relu(.08 - p[:, 0] + p[:, 2]).mean(),
                     F.relu(.08 - p[:, :1] + p[:, 3:]).mean())
            loss = regression + sum(w * v for w, v in zip(args.rank_weights, ranks, strict=True))
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite FR content training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(ids)
        cosine.step()
        head.eval()
        with torch.inference_mode():
            item = dict(epoch=epoch, train_loss=total / len(tx), **summary(head(dx).cpu().numpy(), dev))
        trace.append(item)
        if item["selection_score"] is not None and (best is None or item["selection_score"] > best["selection_score"]):
            best = item
            state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        if best is not None and epoch - best["epoch"] >= args.patience:
            break
    if state is None:
        raise ValueError("No epoch had a defined degraded content correlation")
    head.cpu().load_state_dict(state)
    return head.eval(), best, trace


def bootstrap(content, archive, teacher_matched, style, joint, labels, groups, draws):
    ordered = [np.flatnonzero(np.asarray(groups) == group) for group in sorted(set(groups))]
    rng = np.random.default_rng(20261120)
    def stats(ix):
        ranks = rankdata(labels[ix], axis=0)
        def srcc(x):
            return column_correlations(rankdata(x[ix], axis=0), ranks).mean()
        result = {
            "joint_minus_base_matched_pure_style_macro_srcc": srcc(joint[:, 0]) - srcc(style[:, 0]),
            "joint_matched_gt_wrong": (joint[ix, 0] > joint[ix, 1]).mean(),
            "joint_minus_base_matched_gt_wrong": ((joint[ix, 0] > joint[ix, 1]).mean()
                                                  - (style[ix, 0] > style[ix, 1]).mean()),
            "content_matched_gt_wrong": (content[ix, 0] > content[ix, 1]).mean(),
            "content_matched_gt_degraded": (content[ix, 0] > content[ix, 2]).mean(),
            "degraded_archive_srcc": column_correlations(rankdata(content[ix, 2])[:, None],
                                                         rankdata(archive[ix, 2])[:, None])[0],
            "matched_teacher_rmse": np.mean((content[ix, 0] - teacher_matched[ix])**2)**.5,
        }
        if style.shape[1] > 2:
            result["joint_matched_gt_degraded"] = (joint[ix, 0] > joint[ix, 2]).mean()
        if content.shape[1] > 3:
            result["content_matched_gt_crop80"] = (content[ix, 0] > content[ix, 3]).mean()
        return np.asarray(list(result.values())), list(result)
    point, names = stats(np.arange(len(groups)))
    replicates = np.asarray([stats(np.concatenate([ordered[k] for k in rng.integers(len(ordered), size=len(ordered))]))[0]
                             for _ in range(draws)])
    def ci(v):
        valid = v[np.isfinite(v)]
        return {"interval95": np.quantile(valid, [.025, .975]).tolist() if len(valid) >= 2 else None,
                "valid_draws": len(valid)}
    return {"unit": "paired Omni development source group", "n_groups": len(ordered),
            "samples": draws, "seed": 20261120,
            "statistics": {k: {"point": float(point[i]) if np.isfinite(point[i]) else None,
                               **ci(replicates[:, i])} for i, k in enumerate(names)}}


def calibrate(head, args, train, dev, rows, labels, style):
    with torch.inference_mode():
        train_matched = head(train.x[:, 0]).numpy()
        content = head(dev.x).numpy()
    authors = np.asarray([r["author_style"] for r in rows["train"]])
    anchor_groups = [train_matched[authors == s] for s in STYLES]
    if any(not len(v) for v in anchor_groups):
        raise ValueError("A style has no matched train anchors")
    head.anchors.copy_(torch.tensor([float(np.quantile(v, args.anchor_quantile)) for v in anchor_groups]))
    scale = np.asarray([np.std(v) for v in anchor_groups])
    strength = np.ones_like(scale)
    if args.strength == "inverse-spread":
        strength = (np.median(scale) / scale.clip(min=.03)).clip(.5, 2.)
    style_t = torch.as_tensor(style)
    content_t = torch.as_tensor(content[:, :style.shape[1]])
    baseline = metrics(style[:, 0], labels)
    grid, accepted = [], []
    for alpha in sorted(set(args.alpha)):
        vector = torch.as_tensor(alpha * strength, dtype=head.alphas.dtype)
        joint = hinge(style_t, content_t, head.anchors, vector).numpy()
        score = metrics(joint[:, 0], labels)["macro"]["srcc"]
        delta = score - baseline["macro"]["srcc"] if score is not None else None
        win = strict(joint[:, 0], joint[:, 1])["win_rate"]
        item = {"alpha": alpha, "alpha_by_style": vector.tolist(), "style_macro_srcc": score,
                "delta_vs_base": delta, "joint_matched_gt_wrong": win}
        grid.append(item)
        if delta is not None and delta >= -.002:
            accepted.append(item)
    # Alpha zero is included in every grid and exactly preserves the style base.
    winning = max(accepted, key=lambda x: (x["joint_matched_gt_wrong"], x["style_macro_srcc"], -x["alpha"]))
    head.alphas.copy_(torch.tensor(winning["alpha_by_style"]))
    joint = hinge(style_t, content_t, head.anchors, head.alphas).numpy()
    # Record the exact float32 coefficients which will be used for inference.
    joint_metrics = metrics(joint[:, 0], labels)
    gate = {"degraded_archive_srcc_at_least_0.45": (scalar_metrics(content[:, 2], dev.archive[:, 2])["srcc"] or -1) >= .45,
            "matched_joint_style_srcc_drop_at_most_0.002": joint_metrics["macro"]["srcc"] - baseline["macro"]["srcc"] >= -.002,
            "joint_matched_gt_wrong_at_least_0.90": strict(joint[:, 0], joint[:, 1])["win_rate"] >= .9}
    measures = {
        "style_metrics": baseline, "joint_against_pure_style": joint_metrics,
        "joint_against_archived_joint_label": metrics(joint[:, 0], np.maximum(labels, 1e-6)**.6 *
                                                       np.maximum(dev.archive[:, :1], 1e-6)**.4),
        "base_matched_gt_wrong": strict(style[:, 0], style[:, 1]), "joint_matched_gt_wrong": strict(joint[:, 0], joint[:, 1]),
        "content_against_archive": {t: scalar_metrics(content[:, j], dev.archive[:, j]) for j, t in enumerate(CORE)},
        "content_by_author": content_by_author(rows["dev"], content, dev.archive),
        "content_against_teacher": {t: scalar_metrics(content[:, j], dev.y[:, j].numpy())
                                    for j,t in enumerate(TIERS["dev"]) if dev.mask[:,j].all()},
        "content_matched_gt_control": {t: strict(content[:, 0], content[:, j])
                                       for j,t in enumerate(TIERS["dev"]) if j},
        "anchors": {s: {"train_n": len(v), "tau": float(head.anchors[j]), "alpha": float(head.alphas[j])}
                    for j,(s,v) in enumerate(zip(STYLES, anchor_groups))},
        "alpha_grid": grid, "selected_alpha": winning["alpha"], "dev_gates": gate, "dev_eligible": all(gate.values())}
    if style.shape[1] > 2:
        measures["base_matched_gt_degraded"] = strict(style[:, 0], style[:, 2])
        measures["joint_matched_gt_degraded"] = strict(joint[:, 0], joint[:, 2])
    measures["source_intervals"] = bootstrap(content, dev.archive, dev.y[:, 0].numpy(), style, joint, labels,
                                              [r["group"] for r in rows["dev"]], args.bootstrap_samples)
    return measures, content, joint


def load_frozen(path, *, feature_names, feature_backbone_sha256, style_checkpoint_sha256, device="cpu"):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if (saved["schema"] != SCHEMA or list(feature_names) != saved["feature_names"] or
            saved["backbone_sha256"] != feature_backbone_sha256 or
            saved["style_checkpoint_sha256"] != style_checkpoint_sha256 or tuple(saved["styles"]) != STYLES):
        raise ValueError("Content-head features, encoder identity or frozen style base do not match")
    head = ContentHead(len(feature_names), saved["hidden"])
    head.load_state_dict(saved["head"], strict=True)
    return head.to(device).eval()


def export_predictions(path, pairs, content, style, joint):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "group", "tier", "reference_sha256", "content_score",
                         *["style_" + s for s in STYLES], *["joint_" + s for s in STYLES]])
        for i, pair in enumerate(pairs):
            for j,t in enumerate(TIERS["dev"]):
                # Old frozen style-base runs may have no prediction for the geometry control.
                axes = [*style[i,j], *joint[i,j]] if j < style.shape[1] else [""] * (2 * len(STYLES))
                writer.writerow([pair.id, pair.group, t, reference_hash(pair, t), content[i,j], *axes])


def runner(args):
    rows, pairs, labels, style, base, manifest_sha = inputs(args)
    train, dev = [read_panel(path, split, rows[split], pairs[split], manifest_sha, args.features, args.teacher)
                  for path,split in ((args.train_features,"train"), (args.dev_features,"dev"))]
    if not base["checkpoint_sha256"]:
        raise ValueError("Development style base has no verified checkpoint identity")
    if (train.names != dev.names or any(train.provenance["protocol"][k] != dev.provenance["protocol"][k]
                                        for k in ("backbone", "code_sha256", "dino_sha256"))):
        raise ValueError("Development and training feature/teacher definitions differ")
    if args.teacher == "spatial":
        recorded = train.provenance["protocol"]["dino_sha256"]
        wanted = json.loads((args.archive / "content_calibration.json").read_bytes())["dinov2_sha256"]
        for k in ("config.json", "preprocessor_config.json", "model.safetensors"):
            if recorded.get(k) != wanted[k]:
                raise ValueError("Spatial teacher is not the pinned DINOv2 model")
    configuration = {"feature_set": args.features, "teacher": args.teacher, "seeds": args.seeds,
                     "epochs": args.epochs, "patience": args.patience, "batch_of_targets": args.batch_size,
                     "hidden": args.hidden, "learning_rate": args.learning_rate, "rank_weights": args.rank_weights,
                     "rank_margins": [.20, .08, .08], "smooth_l1_beta": .1, "dropout": .15, "weight_decay": .01,
                     "cosine": True, "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                     "anchor_quantile": args.anchor_quantile, "strength": args.strength,
                     "alpha_grid": args.alpha, "bootstrap_samples": args.bootstrap_samples,
                     "device": args.device, "threads": args.threads,
                     "selection": "(degraded archived SRCC + held-back crop80 win rate - matched teacher RMSE)/3",
                     "spatial_teacher_scale": "(0.5*CLS + 0.35*4x4_mean + 0.15*patch_p20 + 1)/2",
                     "archive_geometry_regression": False,
                     "regression_support": "archived triples" if args.teacher == "archive" else "all nine training tiers"}
    protocol = {"schema": SCHEMA, "base": base, "configuration": configuration,
                "manifest_sha256": manifest_sha, "train_features": train.provenance, "dev_features": dev.provenance,
                "code_sha256": {f: digest(HERE/f) for f in ("fr_r03_content.py", "compare_runs.py")},
                "torch": str(torch.__version__), "numpy": str(np.__version__),
                "n_train_targets": len(pairs["train"]), "n_train_groups": len({r.group for r in pairs["train"]}),
                "n_dev_targets": len(pairs["dev"]), "n_dev_groups": len({r.group for r in pairs["dev"]})}
    key = hashlib.sha256(canonical_bytes(protocol)).hexdigest()
    receipt = args.output / "fit_report.json"
    if args.output.exists():
        info = json.loads(receipt.read_bytes())
        if info["protocol_sha256"] != key or any(digest(args.output/n) != h for n,h in info["outputs_sha256"].items()):
            raise ValueError("Existing content run has a different protocol or incomplete artifacts")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".fr-r03-fit-") as tmp:
        stage = Path(tmp) / "run"
        stage.mkdir()
        runs = []
        primary = 20261120 if 20261120 in args.seeds else args.seeds[0]
        for seed in args.seeds:
            head, best, trace = fit_one(train, dev, args, seed)
            stats, content, joint = calibrate(head, args, train, dev, rows, labels, style)
            pt = stage / f"seed-{seed}.pt"
            torch.save({"schema": SCHEMA, "styles": list(STYLES), "feature_names": train.names,
                        "backbone_sha256": KONIQ_SHA, "style_checkpoint_sha256": base["checkpoint_sha256"],
                        "feature_set": args.features, "hidden": args.hidden, "seed": seed, "epoch": best["epoch"],
                        "head": head.state_dict(), "dev_eligible": stats["dev_eligible"], "protocol_sha256": key}, pt)
            restored = load_frozen(pt, feature_names=dev.names, feature_backbone_sha256=KONIQ_SHA,
                                   style_checkpoint_sha256=base["checkpoint_sha256"])
            with torch.inference_mode():
                predicted = restored(dev.x)
                joint_check = hinge(torch.as_tensor(style), predicted[:, :style.shape[1]], restored.anchors, restored.alphas)
            if (not np.array_equal(predicted.numpy(), content) or not np.array_equal(joint_check.numpy(), joint)):
                raise RuntimeError("Frozen head failed exact development prediction round-trip")
            csv_path = stage / f"dev_predictions_seed-{seed}.csv"
            export_predictions(csv_path, pairs["dev"], content, style, joint)
            report_path = stage / f"dev_seed-{seed}.json"
            json_file(report_path, dict(seed=seed, best=best, metrics=stats, trace=trace))
            if seed == primary:
                (stage / "fr_r03_content_head.pt").write_bytes(pt.read_bytes())
            runs.append({"seed": seed, "epoch": best["epoch"], "report": report_path.name,
                         "degraded_srcc": stats["content_against_archive"]["degraded"]["srcc"],
                         "crop80": stats["content_matched_gt_control"]["crop80"]["win_rate"],
                         "joint_vs_wrong": stats["joint_matched_gt_wrong"]["win_rate"],
                         "style_macro_srcc": stats["joint_against_pure_style"]["macro"]["srcc"],
                         "dev_eligible": stats["dev_eligible"]})
        aggregate = {m: {"mean": float(np.mean([r[m] for r in runs])),
                         "seed_sample_sd": float(np.std([r[m] for r in runs], ddof=1)) if len(runs)>1 else None}
                     for m in ("degraded_srcc","crop80","joint_vs_wrong","style_macro_srcc")}
        report = {"protocol": protocol, "protocol_sha256": key, "seeds": runs, "summary_across_training_seeds": aggregate,
                  "frozen_seed": primary, "frozen_on": "Omni development only; fixed primary seed",
                  "external_validation": "pending; no Kodak or holdout inputs used for fit or selection",
                  "outputs_sha256": {f.name: digest(f) for f in sorted(stage.iterdir())}}
        json_file(stage / "fit_report.json", report)
        stage.rename(args.output)


def legacy_check(args):
    """Reproduce old measured scores as an evaluation control, without fitting an R03 head."""
    rows, pairs, labels, style, base, manifest_sha = inputs(args)
    if base["predictions_sha256"] != "748ceb149fa594b5c5165d3ede6f0f642309773007b0ab3f37167b42e51f46a8":
        raise ValueError("Legacy control requires the selected R01 FR small-batch run")
    ids = [r.id for r in pairs["dev"]]
    idx = archive_index(pairs["dev"])
    archive = np.asarray([r.content for r in pairs["dev"]])
    path = REPO / "results-fr-r02/fit/a05.csv"
    joint, content, checksum = read_tier_scores(path, ids, idx)
    if checksum != "9eb1c7d49d384e62f5e99b913a3e2252d456bb57940cd9552ca5592d81fdca22":
        raise ValueError("Unexpected R02 a05 archived predictions")
    joint, content = joint.transpose(1,0,2), content.T
    measures = {t: scalar_metrics(content[:,i], archive[:,i]) for i,t in enumerate(CORE)}
    stats = {"pure_style_macro": metrics(style[:,0], labels)["macro"],
             "joint_against_pure_style_macro": metrics(joint[:,0], labels)["macro"],
             "base_matched_gt_wrong": strict(style[:,0], style[:,1]),
             "joint_matched_gt_wrong": strict(joint[:,0], joint[:,1]),
             "content_against_archive": measures, "content_by_author": content_by_author(rows["dev"], content, archive),
             "source_intervals": bootstrap(
                 content, archive, archive[:,0], style, joint, labels, [r["group"] for r in rows["dev"]],
                 args.bootstrap_samples)}
    published = json.loads((REPO / "results-fr-r02/dev-report.json").read_bytes())["candidates"]["a05"]
    if any(not np.isclose(measures[t][m], published["content_head_against_archived_dinov2_proxy"][t][m],
                          rtol=0, atol=1e-12) for t in CORE for m in ("srcc","plcc","rmse")):
        raise ValueError("Archived R02 content metrics could not be reproduced")
    if not np.isclose(stats["joint_matched_gt_wrong"]["win_rate"],
                      published["reference_sensitivity"]["mismatched"]["overall"]["strict_win_rate"]):
        raise ValueError("Archived R02 reference win rate differs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    json_file(args.output, {"kind": "archived R02 development control", "n": len(ids), "n_groups": 267,
                            "inputs": {"manifest_sha256": manifest_sha, "base_sha256": base["checkpoint_sha256"],
                                       "r02_predictions_sha256": checksum}, "metrics": stats})


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit")
    old = commands.add_parser("legacy-check")
    for c in (fit, old):
        c.add_argument("--manifest", type=Path, default=HERE/"train_dev.json")
        c.add_argument("--ratings", type=Path, default=LEGACY/"data"/RATINGS_FILE)
        c.add_argument("--archive", type=Path, default=ARCHIVE_ROOT)
        c.add_argument("--base-run", type=Path, default=ARCHIVED_BASE)
        c.add_argument("--output", type=Path, required=True)
        c.add_argument("--bootstrap-samples", type=int, default=2000)
    fit.add_argument("--train-features", required=True, type=Path)
    fit.add_argument("--dev-features", required=True, type=Path)
    fit.add_argument("--features", choices=("f0","f1"), default="f1")
    fit.add_argument("--teacher", choices=("archive","spatial"), default="archive")
    fit.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    fit.add_argument("--threads", type=int, default=2)
    fit.add_argument("--seed","--seeds", dest="seeds", nargs="+", type=int, default=[20261120])
    fit.add_argument("--epochs", type=int, default=60)
    fit.add_argument("--patience", type=int, default=8)
    fit.add_argument("--batch-size", type=int, default=64, help="whole targets, all nine reference/geometry conditions")
    fit.add_argument("--hidden", type=int, default=64)
    fit.add_argument("--learning-rate", type=float, default=.001)
    fit.add_argument("--rank-weights", nargs=3, type=float, default=[.20,.10,.10], metavar=("WRONG","DEGRADED","GEOMETRY"))
    fit.add_argument("--alpha", nargs="+", type=float, default=[0.,.25,.5,1.,2.,4.,8.])
    fit.add_argument("--anchor-quantile", type=float, default=.5)
    fit.add_argument("--strength", choices=("tied","inverse-spread"), default="tied")
    args = p.parse_args()
    if args.bootstrap_samples < 2:
        p.error("Need at least two source-bootstrap draws")
    if args.command == "legacy-check":
        legacy_check(args)
        return
    if (min(args.epochs,args.patience,args.batch_size,args.hidden,args.threads)<1 or len(set(args.seeds))!=len(args.seeds)
            or not all(0 <= s < 2**32 for s in args.seeds) or not 0 <= args.anchor_quantile <= 1
            or not np.isfinite([*args.rank_weights,*args.alpha,args.learning_rate]).all()
            or min([*args.rank_weights,*args.alpha])<0 or args.learning_rate<=0):
        p.error("Invalid fit configuration")
    args.alpha = sorted(set([0.,*args.alpha]))
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    runner(args)


if __name__ == "__main__":
    main()
