"""Train the 32K A3 Stage 2 adapter points on the original A2 model."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

import codec

ROOT = Path(__file__).resolve().parent
REVIEW = Path(os.environ.get("A3_REVIEW_ROOT", ROOT.parent / "review"))
STEPS = 80
CHECKPOINTS = (40, 60, 80)


def options(description, render=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--source", action="append", choices=codec.SOURCES)
    parser.add_argument("--point", action="append", choices=[row[0] for row in codec.POINTS])
    if render:
        parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args()


def selected(args):
    sources = [source for source in codec.SOURCES if not args.source or source in args.source]
    points = [point for point in codec.POINTS if not args.point or point[0] in args.point]
    return sources, points


def experiment_module():
    sys.path.insert(0, str(REVIEW))
    import experiment
    return experiment


def initialized_prior(std, device):
    from upstream.entropy_models import BitEstimator
    model = BitEstimator(1, 1).to(device)
    slope = (math.pi / (math.sqrt(3) * max(std, .15))) ** .25
    with torch.no_grad():
        for layer in (model.f1, model.f2, model.f3, model.f4):
            layer.h.fill_(math.log(math.expm1(slope)))
            layer.b.zero_()
            if layer.a is not None:
                layer.a.zero_()
    return model


@torch.no_grad()
def encode(meta, theta, scale, prior, index):
    codes = torch.round(theta.detach() / scale).int().cpu().numpy()
    radius = min(max(1, int(np.abs(codes).max())), 127)
    values = torch.arange(-radius, radius + 1, device=index.device).float().view(1, 1, -1)
    pmf = prior.get_prob(values, index).flatten().double()
    pmf = torch.cat([pmf, (1 - pmf.sum()).clamp_min(1e-9).view(1)])
    cdf = codec.CXX.pmf_to_quantized_cdf((pmf / pmf.sum()).cpu().tolist(), 16)
    frame = codec.pack(meta, codes, scale, cdf, -radius)
    expected = (codes.astype("float64") * scale).astype("<f4")
    return frame, expected


def initial(theta, meta, target, index):
    std = theta.std().item()
    if not math.isfinite(std) or std <= 0:
        raise ValueError("Invalid Stage 1 vector dispersion")
    low, high = std / 150, std * 12
    best = None
    for _ in range(16):
        scale = math.sqrt(low * high)
        prior = initialized_prior(std / scale, index.device)
        frame, _ = encode(meta, theta, scale, prior, index)
        bpp = codec.measured_bpp(frame, meta)
        if best is None or abs(bpp - target) < best[0]:
            best = (abs(bpp - target), scale, prior, bpp)
        if bpp > target:
            low = scale
        else:
            high = scale
    return best[1:]


@torch.no_grad()
def checkpoint(backend, z, emb, meta, theta, scale, prior, index, target, step):
    raw_frame, raw_expected = encode(meta, theta, scale, prior, index)
    raw_bpp = codec.measured_bpp(raw_frame, meta)
    best = (abs(raw_bpp - target), raw_bpp, scale, raw_frame, raw_expected)
    if raw_bpp >= codec.RATE_CEILING or abs(raw_bpp - target) > target * .10:
        low, high = (scale, scale * 8) if raw_bpp > target else (scale / 8, scale)
        for _ in range(12):
            trial = math.sqrt(low * high)
            frame, expected = encode(meta, theta, trial, prior, index)
            bpp = codec.measured_bpp(frame, meta)
            if (bpp >= codec.RATE_CEILING, abs(bpp - target)) < (
                    best[1] >= codec.RATE_CEILING, best[0]):
                best = (abs(bpp - target), bpp, trial, frame, expected)
            if bpp > target:
                low = trial
            else:
                high = trial
    error, bpp, selected_scale, frame, expected = best
    _, decoded = codec.decode(frame)
    if not np.array_equal(decoded, expected):
        raise RuntimeError("Checkpoint rANS round-trip mismatch")
    shared = backend.model.unilora_theta_d
    rng = torch.Generator(device=index.device).manual_seed(1073)
    shared._parameters["default"] = torch.from_numpy(decoded).to(theta)
    try:
        noisy, timestep, velocity = backend.training_batch(z, rng)
        with torch.autocast("cuda", dtype=backend.dtype):
            loss = torch.nn.functional.mse_loss(backend.predict(noisy, timestep, emb), velocity)
    finally:
        shared._parameters["default"] = theta
    return dict(step=step, target_error=error, measured_bpp=bpp, loss_vel=float(loss),
                learned_scale=scale, scale=selected_scale, learned_scale_bpp=raw_bpp), frame, expected


def train_point(backend, z, emb, source, meta, seedvec, seed_path, tag, target, weight):
    run = ROOT / "fit" / f"{source}-{tag}"
    if all((run / name).is_file() for name in ("training.json", "content.bin", "reference.npy")):
        return
    run.mkdir(parents=True, exist_ok=True)
    shared = backend.model.unilora_theta_d
    assert all(m.unilora_theta_d is shared for m in backend.model.modules() if hasattr(m, "unilora_indices_A"))
    theta = shared["default"]
    seed_tensor = torch.from_numpy(seedvec).to(theta)
    with torch.no_grad():
        theta.copy_(seed_tensor)
    theta.requires_grad_(True)
    device = theta.device
    index = torch.zeros(1, device=device, dtype=torch.long)
    start_s, prior, start_bpp = initial(theta, meta, target, index)
    log_scale = nn.Parameter(torch.tensor(math.log(start_s), device=device))
    optimizer = torch.optim.AdamW([{"params": [theta], "lr": .001},
                                 {"params": [log_scale], "lr": .005},
                                 {"params": prior.parameters(), "lr": .01}], weight_decay=0)
    rng = torch.Generator(device=device).manual_seed(42)
    noise_rng = torch.Generator(device=device).manual_seed(73)
    history, candidates = [], []
    pixels = meta["source_width"] * meta["source_height"]
    for step in range(1, STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        scale = log_scale.exp()
        y = theta / scale + torch.rand(theta.shape, device=device, generator=noise_rng) - .5
        rate = -torch.log2(prior.get_prob(y.view(1, 1, -1), index)).sum() / pixels
        noisy, timestep, velocity = backend.training_batch(z, rng)
        # Keep the dithered weights installed through checkpoint recomputation.
        shared._parameters["default"] = y * scale
        try:
            with torch.autocast("cuda", dtype=backend.dtype):
                loss_vel = torch.nn.functional.mse_loss(backend.predict(noisy, timestep, emb), velocity)
            loss = loss_vel + weight * rate
            loss.backward()
        finally:
            shared._parameters["default"] = theta
        if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in (theta, log_scale, prior.f1.h)):
            raise RuntimeError(f"Invalid Stage 2 gradient on {source} {tag} step {step}")
        optimizer.step()
        history.append(dict(step=step, velocity=float(loss_vel.detach()), estimated_bpp=float(rate.detach()),
                            total=float(loss.detach()), scale=float(log_scale.detach().exp())))
        if step in CHECKPOINTS:
            candidate = checkpoint(backend, z, emb, meta, theta, history[-1]["scale"], prior, index, target, step)
            candidates.append(candidate)
            print(source, tag, candidate[0], flush=True)
    eligible = [c for c in candidates if c[0]["measured_bpp"] < codec.RATE_CEILING]
    if not eligible:
        raise RuntimeError(f"No checkpoint under the rate ceiling for {source} {tag}")
    within_target = [c for c in eligible if c[0]["target_error"] <= target * .10]
    key = "loss_vel" if within_target else "target_error"
    winner, frame, expected = min(within_target or eligible, key=lambda c: (c[0][key], c[0]["target_error"]))
    (run / "content.bin").write_bytes(frame)
    np.save(run / "reference.npy", expected)
    data = dict(source=source, tag=tag, k=codec.K, target=target, lambda_rate=weight, steps=STEPS,
                selected_step=winner["step"], measured_bpp=winner["measured_bpp"], history=history,
                initial_scale=start_s, initial_bpp=start_bpp,
                candidates=[c[0] for c in candidates], initial_packet=str(seed_path),
                initial_packet_sha256=hashlib.sha256(seed_path.read_bytes()).hexdigest(),
                initial_theta_sha256=hashlib.sha256(seedvec.astype("<f4").tobytes()).hexdigest(),
                final_theta_change_l2=float(torch.linalg.vector_norm(theta.detach() - seed_tensor)),
                final_log_scale_gradient=float(log_scale.grad), final_entropy_gradient_norm=float(prior.f1.h.grad.norm()),
                source_entropy_model_sha256=hashlib.sha256((REVIEW / "upstream/entropy_models.py").read_bytes()).hexdigest())
    temporary = run / "training.json.tmp"
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False))
    temporary.replace(run / "training.json")
    print(source, tag, winner["measured_bpp"], flush=True)


def read_seed(experiment, source):
    worktree = ROOT.parents[2]
    fp32 = Path(os.environ.get("A3_STAGE1_FP32_ROOT", REVIEW / "fits" / "sender-32768"))
    fallback = Path(os.environ.get("A3_STAGE1_CONTENT_ROOT",
                                   worktree / "experiments/kodak_style_routes/full24/input/content"))
    path = fp32 / f"{source}__s42__q32.vup"
    if path.is_file():
        meta, vector, _ = experiment.packet.read_packet(path)
        if meta["bits"] != 32:
            raise ValueError(f"Expected FP32 Stage 1 packet: {path}")
    else:
        path = fallback / f"{source}.vup"
        if not path.is_file():
            path = experiment.RX / "content" / f"{source}.vup"
        meta, vector, _ = experiment.packet.read_packet(path)
    if meta["size"] != codec.K or vector.shape != (codec.K,):
        raise ValueError(f"Expected {codec.K}-element Stage 1 packet: {path}")
    return meta, vector, path


def main():
    args = options(__doc__)
    experiment = experiment_module()
    import receiver

    codec.initialize()
    sources, points = selected(args)
    cloud = experiment.CLOUD
    runtime = SimpleNamespace(model=cloud / "vaa-r5/models/Qwen-Image",
                              upstream=cloud / "vaa-r5/src/upstream",
                              vaa=cloud / "omni22-cfg-trial-20261120/runtime")
    receiver.native.gpu_identity(runtime)
    backend = receiver.native.AnchorQwen(runtime)
    seeds = {source: read_seed(experiment, source) for source in sources}
    embeds = backend.embed([meta["caption"] for meta, _, _ in seeds.values()])
    torch.manual_seed(42)
    rank_projection = {(meta["rank"], meta["projection_seed"]) for meta, _, _ in seeds.values()}
    (rank, projection_seed), = rank_projection
    backend.inject(rank, codec.K, projection_seed)
    backend.model.enable_gradient_checkpointing()
    for source, (meta, seedvec, seed_path) in seeds.items():
        backend.model.to("cpu")
        receiver.native.codec.clear_memory()
        row = dict(image=str(Path(os.environ["VAA_CODE_ROOT"]) / "input/sources" / f"{source}.png"),
                   caption=meta["caption"])
        z = backend.latents(row, meta["width"], meta["height"], 42)
        backend.model.to("cuda").train()
        emb = [value.cuda() for value in embeds[meta["caption"]]]
        for point in points:
            train_point(backend, z, emb, source, meta, seedvec, seed_path, *point)


if __name__ == "__main__":
    main()
