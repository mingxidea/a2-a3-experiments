"""Qwen-Image flow Euler sampler for the six bitrate-independent A7 schedules."""
from contextlib import contextmanager
from dataclasses import dataclass
from math import cos, pi


@dataclass(frozen=True)
class Schedule:
    content: tuple
    style: tuple
    alpha: tuple
    transition: tuple
    neutral_steps: int
    gamma: float

    def step(self, index):
        start, end = self.transition
        u = min(1., max(0., (index / 29 - start) / (end - start)))
        weight = (1 - cos(pi * u)) / 2
        return tuple(lo + (hi - lo) * weight for lo, hi in (self.content, self.style, self.alpha))


SCHEMES = {
    "S0_baseline": Schedule((1, 1), (1, 1), (.65, .65), (0, 1), 0, 1),
    "S1_early_content_ramp": Schedule((1.6, .45), (.2, 1.1), (.85, .65), (.2, .7), 0, 1),
    "S2_early_neutral_prompt": Schedule((1.6, .45), (.15, 1.12), (.88, .65), (.2, .7), 6, 1),
    "S3_heavy_early_anchor": Schedule((2., .35), (0, 1.15), (1., .65), (.15, .6), 5, 1),
    "S4_front_loaded_sigmas": Schedule((1.7, .45), (.15, 1.12), (.9, .65), (.2, .68), 5, 1.35),
    "S4b_dense_early_sigmas": Schedule((1.7, .45), (.15, 1.12), (.9, .65), (.2, .68), 5, .75),
}


@contextmanager
def dynamic_layers(model, content, style):
    import torch
    from torch.nn.functional import linear

    if content.keys() != style.keys() or len(content) != 240:
        raise ValueError("Expected the same 240 adapted QKVO modules in each bank")
    state = {"base_view": False, "step": (1, 1)}
    handles = []

    def make_hook(a, b, rank):
        def add(module, inputs, output):
            if state["base_view"]:
                return output
            h = linear(inputs[0].to(a.dtype), a)
            gc, gs = state["step"]
            if (gc, gs) != (1, 1):
                h = torch.cat((h[..., :rank] * gc, h[..., rank:] * gs), dim=-1)
            return (output + linear(h, b)).to(output.dtype)
        return add

    try:
        for name, (ac, bc) in content.items():
            layer = model.get_submodule(name)
            astyle, bstyle = style[name]
            a = torch.cat([ac, astyle], dim=0).to(layer.weight.device)
            b = torch.cat([bc, bstyle], dim=1).to(layer.weight.device)
            handles.append(layer.register_forward_hook(make_hook(a, b, ac.shape[0])))
        yield state
    finally:
        for handle in handles:
            handle.remove()


def sample(backend, width, height, schedule, state, neutral, styled, negative):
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
    grid = native if schedule.gamma == 1 else native[0] * (native / native[0]).pow(schedule.gamma)
    if cfg.get("stochastic_sampling", False):
        raise ValueError("Deterministic Euler scheduler required")
    shapes = [[(1, height // pipe.vae_scale_factor // 2, width // pipe.vae_scale_factor // 2)]]

    def prepare(pair):
        emb, mask = (v.to(device) for v in pair)
        return dict(encoder_hidden_states=emb, encoder_hidden_states_mask=mask, txt_seq_lens=mask.sum(1).tolist())

    neutral, styled, negative = (prepare(pair) for pair in (neutral, styled, negative))
    pipe.scheduler.set_begin_index(0)
    for k in range(30):
        gc, gs, alpha = schedule.step(k)
        state["step"] = gc, gs
        t = timesteps[k] if schedule.gamma == 1 else (grid[k] * 1000).to(device)
        args = dict(hidden_states=z, timestep=t.expand(1).to(z.dtype) / 1000, guidance=None,
                    img_shapes=shapes, attention_kwargs=None, return_dict=False)
        prompt = neutral if k < schedule.neutral_steps else styled
        state["base_view"] = False
        with model.cache_context("cond"):
            adapted = model(**args, **prompt)[0]
        state["base_view"] = True
        base = model(**args, **prompt)[0]
        uncond = model(**args, **negative)[0]
        p = base + alpha * (adapted - base)
        g = uncond + 4 * (p - uncond)
        velocity = g * (p.norm(dim=-1, keepdim=True) / g.norm(dim=-1, keepdim=True).clamp_min(1.e-6))
        # Retain the frozen scheduler's dtype handling for the native grid.
        if schedule.gamma == 1:
            z = pipe.scheduler.step(velocity, t, z, return_dict=False)[0]
        else:
            z = (z.float() + (grid[k+1] - grid[k]) * velocity.float()).to(z.dtype)
    if not torch.isfinite(z).all():
        raise RuntimeError("Nonfinite denoised latent")
    return z, dict(native_sigmas=native.tolist(), used_sigmas=grid.tolist(), shift_mu=float(mu))
