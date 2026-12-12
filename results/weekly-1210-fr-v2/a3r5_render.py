"""Render the A3R5 pilot with S0 gains and an exact inserted starting sigma."""
import argparse
from dataclasses import asdict
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from a3r5 import PILOT_STYLES, RATES, read, sha

def sample(backend, width, height, schedule, state, styled, negative, anchor, sigma):
    import importlib
    import torch
    import numpy as np

    pipe = backend.pipe
    model = backend.model
    api = importlib.import_module(pipe.prepare_latents.__module__)
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(42)
    z = pipe.prepare_latents(1, model.config.in_channels // 4, height, width,
                             styled[0].dtype, device, generator, None)
    cfg = pipe.scheduler.config
    mu = api.calculate_shift(z.shape[1], cfg.get("base_image_seq_len", 256), cfg.get("max_image_seq_len", 4096),
                             cfg.get("base_shift", .5), cfg.get("max_shift", 1.15))
    timesteps, _ = api.retrieve_timesteps(pipe.scheduler, 30, device, sigmas=np.linspace(1., 1/30, 30), mu=mu)
    native = pipe.scheduler.sigmas.detach().float().cpu()
    if len(native) != 31 or native[-1] != 0 or not (native[:-1] > native[1:]).all():
        raise ValueError("Expected a strictly descending 30-step native scheduler grid")
    grid = torch.cat((native.new_tensor([sigma]), native[native < sigma]))
    encoded = backend.encode_image(anchor).to(device=z.device, dtype=z.dtype)
    if encoded.shape != z.shape:
        raise ValueError("VAE anchor and native noise shapes differ")
    z = ((1 - sigma) * encoded + sigma * z).to(z.dtype)
    if cfg.get("stochastic_sampling", False):
        raise ValueError("Deterministic Euler scheduler required")
    shapes = [[(1, height // pipe.vae_scale_factor // 2, width // pipe.vae_scale_factor // 2)]]

    def prepare(pair):
        emb, mask = (v.to(device) for v in pair)
        return dict(encoder_hidden_states=emb, encoder_hidden_states_mask=mask, txt_seq_lens=mask.sum(1).tolist())

    styled, negative = (prepare(pair) for pair in (styled, negative))

    for k in range(len(grid) - 1):
        gc, gs, alpha = schedule.step(k)
        state["step"] = gc, gs
        t = (grid[k] * 1000).to(device)
        args = dict(hidden_states=z, timestep=t.expand(1).to(z.dtype) / 1000, guidance=None,
                    img_shapes=shapes, attention_kwargs=None, return_dict=False)
        prompt = styled
        state["base_view"] = False
        with model.cache_context("cond"):
            adapted = model(**args, **prompt)[0]
        state["base_view"] = True
        base = model(**args, **prompt)[0]
        uncond = model(**args, **negative)[0]
        p = base + alpha * (adapted - base)
        g = uncond + 4 * (p - uncond)
        velocity = g * (p.norm(dim=-1, keepdim=True) / g.norm(dim=-1, keepdim=True).clamp_min(1.e-6))
        z = (z.float() + (grid[k+1] - grid[k]) * velocity.float()).to(velocity.dtype)
    if not torch.isfinite(z).all():
        raise RuntimeError("Nonfinite denoised latent")
    return z, dict(native_sigmas=native.tolist(), used_sigmas=grid.tolist(), shift_mu=float(mu))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("a7", "a2", "streams", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    sys.path[:0] = [str(args.a7 / "receiver"), str(args.a7 / "inputs"), str(args.a2)]
    import codec_a3r4 as codec
    import receiver
    from pilot import atomic, csv_bytes
    from sampler import SCHEMES, dynamic_layers
    from style_condition.kodak24_receive import read_styles

    codec.initialize()
    assets = args.a2 / "received"
    registry = json.loads((assets / "manifest.json").read_bytes())
    banks = {r["id"]: r for r in registry["styles"]}
    descriptions = read_styles(assets / "style_prompts.json")
    cloud = Path("/root/cloud-storage")
    runtime = SimpleNamespace(
        model=Path(os.getenv("VAA_MODEL", cloud / "vaa-r5/models/Qwen-Image")),
        upstream=Path(os.getenv("VAA_UPSTREAM", cloud / "vaa-r5/src/upstream")),
        vaa=Path(os.getenv("VAA_RUNTIME", cloud / "omni22-cfg-trial-20261120/runtime")),
    )
    native = receiver.native
    runtime_id = native.gpu_identity(runtime)
    torch = native.codec.torch
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    code_digest = {str(path.name): sha(path.read_bytes()) for path in (
        Path(__file__), Path(__file__).with_name("a3r5.py"), args.a7 / "receiver/sampler.py",
    )}
    backend = native.AnchorQwen(runtime)
    backend.vae.to("cuda")
    if getattr(backend.model, "is_cache_enabled", False):
        backend.model.disable_cache()
    schedule = SCHEMES["S0_baseline"]
    jobs = {}
    content = {}
    for source in ("kodim03", "kodim13", "kodim23"):
        for tag in RATES:
            for style in PILOT_STYLES:
                path = args.streams / f"{source}-{tag}" / f"{style}.installed.bin"
                meta, vector, anchor, audit = read(path, codec)
                if audit["style"] != style:
                    raise ValueError(f"Style request mismatch: {path}")
                previous = content.setdefault((source, tag), (meta, vector, path))
                if previous[0] != meta or previous[1].tobytes() != vector.tobytes():
                    raise ValueError(f"Conflicting per-style content: {path}")
                jobs[source, tag, style] = anchor, audit, f"{descriptions[style]} {meta['caption']}"
    with torch.inference_mode():
        embeddings = backend.embed(sorted({"", *(job[2] for job in jobs.values())}))
        content_factors = receiver.extract_factors(backend, content)
        style_factors = receiver.extract_factors(backend, {
            style: receiver.read_adapter(assets / banks[style]["bank"], banks[style]["bank_sha256"])
            for style in PILOT_STYLES
        })
        for sigma in (.85, .90):
            scheme = f"A3R5_sigma{round(sigma * 100):03d}"
            rows = []
            for (source, tag, style), (anchor, audit, prompt) in jobs.items():
                image = args.output / scheme / f"{source}-{tag}" / f"{style}.png"
                receipt = image.with_suffix(".json")
                config = dict(width=anchor.width, height=anchor.height, seed=42, denoise_steps=30,
                              sigma=sigma, cfg=4, native_cfg=True)
                record = dict(source=source, tag=tag, scheme=scheme, **audit, runtime=runtime_id,
                              schedule=asdict(schedule), positive_prompt=prompt, negative_prompt="",
                              style_sha256=banks[style]["bank_sha256"], config=config, code_sha256=code_digest)
                old = json.loads(receipt.read_bytes()) if receipt.is_file() else {}
                if (not image.is_file() or old.get("output_sha256") != sha(image.read_bytes())
                        or any(old.get(k) != v for k, v in json.loads(json.dumps(record)).items())):
                    with dynamic_layers(backend.model, content_factors[source, tag], style_factors[style]) as state:
                        z, trace = sample(backend, anchor.width, anchor.height, schedule, state,
                                          embeddings[prompt], embeddings[""], anchor, sigma)
                    buf = BytesIO()
                    backend.render(z, config).save(buf, format="PNG")
                    atomic(image, buf.getvalue())
                    atomic(receipt, json.dumps(dict(**record, **trace, output_sha256=sha(buf.getvalue())),
                                               indent=2).encode())
                rows.append(dict(id=f"{scheme}-{source}-{tag}-{style}", source=source, tag=tag, style=style,
                                 scheme=scheme, image=str(image.resolve()), receipt=str(receipt.resolve()),
                                 installed_bpp=audit["installed_bpp"]))
                print(f"{len(rows)}/48 {image}", flush=True)
            atomic(args.output / scheme / "manifest.csv", csv_bytes(rows))


if __name__ == "__main__":
    main()

