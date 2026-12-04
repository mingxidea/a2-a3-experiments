"""Fit and apply a content correction to a frozen R01 Style-TOPIQ-FR model."""

from collections.abc import Sequence
import hashlib
import importlib
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import torch
from torch import nn
from torch.nn import functional as F


BASE_SOURCE = Path("results/A3/new10-pipeline/style_topiq.py")
GRID_SIZE = 2
FEATURE_SCHEMA = 1
CHECKPOINT_SCHEMA = 1


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_base(repo, checkpoint, device="cpu", *, expected_sha256=None):
    """Restore the complete frozen FR state from a verified R01 training checkpoint."""
    repo = Path(repo).resolve(strict=True)
    checkpoint = Path(checkpoint)
    if expected_sha256 is not None and file_sha256(checkpoint) != expected_sha256:
        raise ValueError("FR base checkpoint SHA-256 mismatch")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    protocol = saved["protocol"]
    settings = protocol["settings"]
    if protocol["schema"] != 1 or settings["mode"] != "fr" or settings["variant"] == "frozen-v1":
        raise ValueError("Expected an R01 FR candidate checkpoint")
    source = repo / BASE_SOURCE
    if file_sha256(source) != protocol["pipeline_sha256"]:
        raise ValueError("Pinned R01 pipeline source SHA-256 mismatch")
    sys.path.insert(0, str(source.parent))
    try:
        pipeline = importlib.import_module("style_topiq")
    finally:
        sys.path.remove(str(source.parent))
    if Path(pipeline.__file__).resolve() != source or tuple(protocol["styles"]) != pipeline.STYLES:
        raise ValueError("R01 model source or style order mismatch")
    fr = importlib.import_module("preference_model.omni22.new_topiq_fr")
    if not Path(fr.__file__).resolve().is_relative_to(repo):
        raise ValueError("R01 FR model package did not resolve to the pinned repository")
    model = fr.network()
    model.score_linear = pipeline.Preference(model, "mlp").head
    model.load_state_dict(saved["model"], strict=True)
    return model.requires_grad_(False).to(device).eval()


def _check_images(target, reference):
    if (target.ndim != 4 or target.shape != reference.shape or target.shape[0] < 1
            or target.shape[1] != 3 or target.device != reference.device):
        raise ValueError("Expected equally shaped target/reference RGB batches on the same device")


@torch.no_grad()
def encode_images(base, images):
    """Extract the frozen ResNet feature pyramid for preprocessed RGB input in [0, 1]."""
    base.eval()
    return base.semantic_model(base.preprocess(images))


@torch.no_grad()
def pair_features(target_features: Sequence, reference_features: Sequence):
    """Compute locationwise, globally pooled and grid-pooled cosine features per level."""
    if len(target_features) != len(reference_features) or not target_features:
        raise ValueError("Expected matching nonempty feature pyramids")
    columns = []
    for target, reference in zip(target_features, reference_features, strict=True):
        if target.ndim != 4 or target.shape != reference.shape:
            raise ValueError("Feature pyramid levels must have matching [B,C,H,W] shapes")
        target, reference = target.float(), reference.float()
        spatial = F.cosine_similarity(target, reference, dim=1)
        global_cos = F.cosine_similarity(target.mean(dim=(2, 3)), reference.mean(dim=(2, 3)), dim=1)
        grid_cos = F.cosine_similarity(
            F.adaptive_avg_pool2d(target, GRID_SIZE),
            F.adaptive_avg_pool2d(reference, GRID_SIZE),
            dim=1,
        )
        columns.extend((spatial.mean(dim=(1, 2))[:, None],
                        spatial.flatten(1).std(dim=1, unbiased=False)[:, None],
                        global_cos[:, None], grid_cos.flatten(1)))
    return torch.cat(columns, dim=1)


@torch.no_grad()
def extract_batch(base, target, reference, *, include_style=False):
    """Return pair features and optionally raw R01 style probabilities."""
    _check_images(target, reference)
    if not include_style:
        encoded = encode_images(base, torch.cat((target, reference), dim=0))
        target_features, reference_features = zip(*(level.chunk(2) for level in encoded), strict=True)
        return pair_features(target_features, reference_features), None
    base.eval()
    if getattr(base, "test_img_size", None) is not None:
        # Keep both the content features and original score on the same nominal image size.
        raise ValueError("Expected the pinned FR candidate without test-time resizing")
    features = []

    def capture(_module, _inputs, output):
        features.append(output)

    handle = base.semantic_model.register_forward_hook(capture)
    try:
        style = base.forward_cross_attention(target, reference).sigmoid()
    finally:
        handle.remove()
    if len(features) != 2:
        raise RuntimeError("Expected the original FR forward to encode target and reference once each")
    return pair_features(*features), style


class ContentHead(nn.Module):
    """Regress a bounded content score from standardized pair features."""

    def __init__(self, input_dim, hidden_dim=48):
        super().__init__()
        if input_dim < 1 or hidden_dim < 1:
            raise ValueError("Content dimensions must be positive")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.register_buffer("anchor", torch.tensor(1.0))
        self.register_buffer("feature_mean", torch.zeros(input_dim))
        self.register_buffer("feature_scale", torch.ones(input_dim))
        self.layers = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))

    def forward(self, features):
        normalized = (features - self.feature_mean) / self.feature_scale
        return self.layers(normalized).squeeze(-1).sigmoid()


def fit_head(features, targets, *, ranking_pairs=None, matched_indexes=None, epochs=30, batch_size=128,
             hidden_dim=48, learning_rate=1e-3, ranking_weight=0.10, ranking_margin=0.10,
             seed=20261120, device=None):
    """Train on continuous archive targets and optional same-target matched/mismatched pairs."""
    features = torch.as_tensor(features, dtype=torch.float32, device=device).detach()
    targets = torch.as_tensor(targets, dtype=torch.float32, device=features.device).detach()
    if (features.ndim != 2 or len(features) < 2 or targets.shape != (len(features),)
            or not torch.isfinite(features).all()
            or not (torch.isfinite(targets) & (targets >= 0) & (targets <= 1)).all()):
        raise ValueError("Expected finite [N,D] features and N continuous targets in [0, 1]")
    if (epochs < 1 or batch_size < 1 or not math.isfinite(learning_rate) or learning_rate <= 0
            or not math.isfinite(ranking_weight) or ranking_weight < 0 or not 0 <= ranking_margin <= 1):
        raise ValueError("Invalid content training settings")
    if ranking_pairs is not None:
        pairs = torch.as_tensor(ranking_pairs, device=features.device)
        if (pairs.dtype not in (torch.int32, torch.int64) or pairs.ndim != 2 or pairs.shape[1] != 2
                or (pairs < 0).any() or (pairs >= len(features)).any()
                or (pairs[:, 0] == pairs[:, 1]).any()):
            raise ValueError("ranking_pairs must contain [matched, mismatched] row indexes")
    else:
        pairs = None
    generator = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        head = ContentHead(features.shape[1], hidden_dim).to(features.device)
    head.feature_mean.copy_(features.mean(dim=0))
    head.feature_scale.copy_(features.std(dim=0, unbiased=False).clamp_min(1e-4))
    optimizer = torch.optim.AdamW(head.parameters(), lr=learning_rate)
    for _ in range(epochs):
        order = torch.randperm(len(features), generator=generator).to(features.device)
        for indexes in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            predicted = head(features[indexes])
            loss = F.smooth_l1_loss(predicted, targets[indexes], beta=0.10)
            if pairs is not None and len(pairs) and ranking_weight:
                sample = torch.randint(len(pairs), (len(indexes),), generator=generator).to(features.device)
                ranked = head(features[pairs[sample]])
                loss = loss + ranking_weight * F.relu(ranking_margin - ranked[:, 0] + ranked[:, 1]).mean()
            loss.backward()
            optimizer.step()
    head.eval()
    if matched_indexes is not None:
        matched = torch.as_tensor(matched_indexes, device=features.device)
        if (matched.dtype not in (torch.int32, torch.int64) or matched.ndim != 1 or not len(matched)
                or (matched < 0).any() or (matched >= len(features)).any()):
            raise ValueError("matched_indexes must contain valid training row indexes")
        with torch.no_grad():
            head.anchor.copy_(head(features[matched]).mean())
    return head


def calibrate_style(raw_style, content, alpha, *, anchor=1.0):
    """Apply alpha * (content - anchor) in style-logit space with an exact bypass at alpha=0."""
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("Expected a finite, nonnegative calibration strength")
    if raw_style.ndim != 2 or content.shape != (len(raw_style),):
        raise ValueError("Expected [B, styles] scores and [B] content")
    if alpha == 0:
        return raw_style
    logits = torch.logit(raw_style.float())
    adjusted = (logits + alpha * (content.float()[:, None] - anchor)).sigmoid()
    return torch.where((raw_style == 0) | (raw_style == 1), raw_style, adjusted)


@torch.no_grad()
def predict_batch(base, head, target, reference, alpha):
    features, raw_style = extract_batch(base, target, reference, include_style=True)
    content = head(features)
    return {"raw_style": raw_style, "content": content, "calibrated": calibrate_style(raw_style, content, alpha, anchor=head.anchor)}


def save_head(path, head, base_checkpoint, alpha, *, metadata=None):
    """Save the correction and its base identity; the R01 checkpoint stays separate."""
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("Expected a finite, nonnegative calibration strength")
    path = Path(path)
    artifact = {
        "schema": CHECKPOINT_SCHEMA,
        "feature_schema": FEATURE_SCHEMA,
        "base_sha256": file_sha256(base_checkpoint),
        "alpha": float(alpha),
        "input_dim": head.input_dim,
        "hidden_dim": head.hidden_dim,
        "head": head.state_dict(),
        "metadata": dict(metadata or {}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        staged = Path(stream.name)
        try:
            torch.save(artifact, stream)
            stream.close()
            os.replace(staged, path)
        finally:
            staged.unlink(missing_ok=True)


def load_head(path, base_checkpoint, device="cpu"):
    """Return the saved head and default alpha after checking the exact R01 base file."""
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    if artifact["schema"] != CHECKPOINT_SCHEMA or artifact["feature_schema"] != FEATURE_SCHEMA:
        raise ValueError("Unsupported FR content checkpoint schema")
    if file_sha256(base_checkpoint) != artifact["base_sha256"]:
        raise ValueError("FR content checkpoint refers to a different base")
    alpha = artifact["alpha"]
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("Invalid checkpoint calibration strength")
    head = ContentHead(artifact["input_dim"], artifact["hidden_dim"])
    head.load_state_dict(artifact["head"], strict=True)
    return head.to(device).eval(), alpha
