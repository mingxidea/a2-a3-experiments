"""Sender-conditioned UniLoRA in independently decodable Phase 2 image packets."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
from PIL import Image

from .phase2_packet import canonical_json, file_sha256, read_packet, write_packet


DEFAULT_VAA = Path(json.loads((Path(__file__).resolve().parents[1] / "runtime.json")
                              .read_text(encoding="utf-8"))["vaa_workspace"])


def record(path, value):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(canonical_json(value).decode("utf-8") + "\n")


def clear_memory():
    gc.collect()
    torch.cuda.empty_cache()


def shared_identity(backend, model, base, upstream, onevector_file):
    roots = [("model", model)]
    if backend == "sd-turbo-smoke":
        roots.extend((dirname, base / dirname) for dirname in ("unet", "vae"))
    scope = {"backend": backend, "adapter_source": file_sha256(onevector_file),
             "codec_source": file_sha256(Path(__file__)),
             "libraries": {package: import_version(package) for package in
                           ("numpy", "torch", "diffusers", "transformers")}}
    scope["files"] = {"unilora_utils.py": file_sha256(upstream / "unilora_utils.py")}
    for path in sorted((upstream / "unilora").glob("*.py")):
        scope["files"][f"upstream/{path.name}"] = file_sha256(path)
    if backend == "qwen-image":
        for relative in ("pipelines/pipeline_qwenimage.py", "data_utils.py"):
            scope["files"][f"upstream/{relative}"] = file_sha256(upstream / relative)
    for name, root in roots:
        if not root.is_dir():
            raise FileNotFoundError(root)
        paths = sorted(path for path in root.rglob("*") if path.is_file()
                       and ".cache" not in path.relative_to(root).parts
                       and path.suffix in {".safetensors", ".json", ".txt", ".model"})
        if not paths:
            raise ValueError(f"No shared files found in {root}")
        for path in paths:
            key = f"{name}/{path.relative_to(root).as_posix()}"
            scope["files"][key] = file_sha256(path)
    return hashlib.sha256(canonical_json(scope)).hexdigest(), scope


def import_version(package):
    from importlib.metadata import version
    return version(package)


def load_upstream(args):
    global torch, onevector
    import torch
    sys.path.insert(0, str(args.upstream))
    sys.path.insert(0, str(args.vaa / "vaa"))
    import onevector
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("An NVIDIA CUDA runtime is required")


class QwenBackend:
    def __init__(self, args):
        from pipelines.pipeline_qwenimage import QwenImagePipeline

        class MemoryPipeline(QwenImagePipeline):
            @property
            def _execution_device(self):
                return torch.device("cuda")

        if torch.cuda.mem_get_info()[1] < 44 * 2**30:
            raise RuntimeError("The full BF16 Qwen sender requires the previously used 48 GiB GPU class")
        for path in ("transformer", "text_encoder", "vae"):
            if not list((args.model / path).glob("*.safetensors")):
                raise FileNotFoundError(f"Missing Qwen-Image {path} safetensors")
        self.pipe = MemoryPipeline.from_pretrained(str(args.model), torch_dtype=torch.bfloat16,
                                                   local_files_only=True)
        self.dtype = torch.bfloat16
        self.model = self.pipe.transformer
        self.vae = self.pipe.vae.eval().requires_grad_(False)
        self.encoder = self.pipe.text_encoder.eval().requires_grad_(False)

    def embed(self, captions):
        self.encoder.to("cuda")
        with torch.no_grad():
            cache = {text: tuple(t.cpu() for t in self.pipe.encode_prompt(
                prompt=text, device="cuda", max_sequence_length=512)) for text in captions}
        self.pipe.text_encoder = self.encoder = None
        clear_memory()
        return cache

    def latents(self, row, width, height, seed):
        from data_utils import encode_images_to_latents
        self.vae.to("cuda")
        try:
            torch.manual_seed(seed)
            result, _, shapes = encode_images_to_latents([(row["image"], row["caption"])], self.pipe,
                                                         height, width, "cuda", self.dtype)
        finally:
            self.vae.to("cpu")
            clear_memory()
        self.shapes = shapes
        return result[0]

    def inject(self, rank, size, projection_seed):
        names = onevector.inject(self.model, rank=rank, vector_size=size, proj_seed=projection_seed)
        if len(names) != 240:
            raise RuntimeError(f"Expected 240 Qwen QKVO layers, found {len(names)}")
        return names

    def training_batch(self, z, rng):
        noise = torch.randn(z.shape, device="cuda", dtype=self.dtype, generator=rng)
        t = torch.rand((1, 1, 1), device="cuda", dtype=self.dtype, generator=rng)
        return (1 - t) * z + t * noise, t[:, 0, 0], (noise - z).float()

    def predict(self, z, t, embedding):
        emb, mask = embedding
        return self.model(hidden_states=z, timestep=t, encoder_hidden_states=emb,
                          encoder_hidden_states_mask=mask, img_shapes=self.shapes,
                          txt_seq_lens=mask.sum(dim=1).tolist(), return_dict=False)[0].float()

    def edit_latent(self, source, styled, negative, settings):
        """Partially noise the source, then denoise under the frozen styled teacher."""
        adapters = [module for module in self.model.modules() if hasattr(module, "unilora_indices_A")]
        rng = torch.Generator(device="cuda").manual_seed(settings.sender_seed + 1)
        grid = torch.linspace(settings.edit_sigma, 0, settings.edit_steps + 1, device="cuda")
        with torch.no_grad():
            noise = torch.randn(source.shape, dtype=self.dtype, device="cuda", generator=rng)
            z = ((1 - grid[0]) * source + grid[0] * noise).to(self.dtype)
            for module in adapters:
                module.disable_adapters = True
            was_training = self.model.training
            self.model.eval()
            try:
                for now, next_t in zip(grid[:-1], grid[1:]):
                    t = now.reshape(1).to(self.dtype)
                    cond = self.predict(z, t, styled)
                    uncond = self.predict(z, t, negative)
                    guided = uncond + settings.edit_guidance * (cond - uncond)
                    guided *= cond.norm(dim=-1, keepdim=True) / guided.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    z = (z.float() + (next_t - now) * guided).to(self.dtype)
                if not torch.isfinite(z).all():
                    raise RuntimeError("Nonfinite sender teacher latent")
                return z
            finally:
                self.model.train(was_training)
                for module in adapters:
                    module.disable_adapters = False

    def denoise(self, embedding, header):
        embed, mask = embedding
        return self.pipe(prompt_embeds=embed, prompt_embeds_mask=mask, width=header["width"],
                         height=header["height"], true_cfg_scale=1.0, output_type="latent",
                         num_inference_steps=header["denoise_steps"],
                         generator=torch.Generator(device="cuda").manual_seed(header["seed"])).images

    def render(self, latent, header):
        z = self.pipe._unpack_latents(latent, header["height"], header["width"], self.pipe.vae_scale_factor)
        mean = z.new_tensor(self.vae.config.latents_mean).view(1, -1, 1, 1, 1)
        std = z.new_tensor(self.vae.config.latents_std).view(1, -1, 1, 1, 1)
        pixels = self.vae.decode(z * std + mean, return_dict=False)[0][:, :, 0]
        return self.pipe.image_processor.postprocess(pixels, output_type="pil")[0]


class SDTurboSmokeBackend:
    def __init__(self, args):
        from diffusers import AutoencoderKL, EulerAncestralDiscreteScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        self.dtype = torch.float16
        self.model = UNet2DConditionModel.from_pretrained(args.sd_base / "unet", torch_dtype=self.dtype,
                                                          local_files_only=True)
        self.vae = AutoencoderKL.from_pretrained(args.sd_base / "vae", torch_dtype=self.dtype,
                                                 local_files_only=True).eval().requires_grad_(False)
        self.tokenizer = CLIPTokenizer.from_pretrained(args.model / "tokenizer", local_files_only=True)
        self.encoder = CLIPTextModel.from_pretrained(args.model / "text_encoder", torch_dtype=self.dtype,
                                                     variant="fp16", local_files_only=True).eval().requires_grad_(False)
        self.scheduler = EulerAncestralDiscreteScheduler.from_pretrained(args.model / "scheduler",
                                                                         local_files_only=True)
        self.scheduler_type = EulerAncestralDiscreteScheduler

    def embed(self, captions):
        self.encoder.to("cuda")
        cache = {}
        with torch.no_grad():
            for text in captions:
                tokens = self.tokenizer(text, return_tensors="pt", truncation=True, padding="max_length",
                                        max_length=self.tokenizer.model_max_length).input_ids.cuda()
                cache[text] = (self.encoder(tokens)[0].cpu(),)
        self.encoder = None
        clear_memory()
        return cache

    def latents(self, row, width, height, seed):
        self.vae.to("cuda")
        with Image.open(row["image"]) as image, torch.no_grad():
            rgb = image.convert("RGB").resize((width, height), Image.Resampling.BICUBIC)
            pixels = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).unsqueeze(0)
            pixels = pixels.to("cuda", self.dtype) / 127.5 - 1
            latent = self.vae.encode(pixels).latent_dist.mode() * self.vae.config.scaling_factor
        self.vae.to("cpu")
        clear_memory()
        return latent

    def inject(self, rank, size, projection_seed):
        from unilora_utils import inject_unilora

        self.model.requires_grad_(False)
        names = inject_unilora(self.model, r"\.transformer_blocks\.\d+\.attn[12]\.(?:to_q|to_k|to_v|to_out\.0)$",
                               rank, size, projection_seed)
        if not names:
            raise RuntimeError("No SD-Turbo attention projections matched")
        return names

    def training_batch(self, z, rng):
        noise = torch.randn(z.shape, device="cuda", dtype=self.dtype, generator=rng)
        timestep = torch.randint(180, 950, (1,), device="cuda", generator=rng)
        alpha = self.scheduler.alphas_cumprod.to("cuda")[timestep].reshape(1, 1, 1, 1).to(self.dtype)
        return alpha.sqrt() * z + (1 - alpha).sqrt() * noise, timestep, noise.float()

    def predict(self, z, t, embedding):
        return self.model(z, t, encoder_hidden_states=embedding[0], return_dict=False)[0].float()

    def denoise(self, embedding, header):
        schedule = self.scheduler_type.from_config(self.scheduler.config)
        schedule.set_timesteps(header["denoise_steps"], device="cuda")
        rng = torch.Generator(device="cuda").manual_seed(header["seed"])
        z = torch.randn((1, self.model.config.in_channels, header["height"] // 8, header["width"] // 8),
                        dtype=self.dtype, device="cuda", generator=rng) * schedule.init_noise_sigma
        for timestep in schedule.timesteps:
            pred = self.predict(schedule.scale_model_input(z, timestep), timestep, embedding).to(self.dtype)
            z = schedule.step(pred, timestep, z, generator=rng).prev_sample
        return z

    def render(self, latent, header):
        pixels = self.vae.decode(latent / self.vae.config.scaling_factor, return_dict=False)[0]
        rgb = ((pixels[0].float() / 2 + 0.5).clamp(0, 1).permute(1, 2, 0) * 255).round()
        return Image.fromarray(rgb.to(torch.uint8).cpu().numpy())


def optimize(backend, settings, neutral, styled, z, strength):
    """Fit a source latent and transfer the frozen predictor's style residual to the vector."""
    import torch.nn.functional as F

    model = backend.model
    theta = model.unilora_theta_d["default"]
    rng = torch.Generator(device="cuda").manual_seed(settings.sender_seed)
    opt = torch.optim.AdamW([theta], lr=settings.lr, weight_decay=1e-4)
    if hasattr(model, "enable_gradient_checkpointing"):
        model.enable_gradient_checkpointing()
    adapters = [module for module in model.modules() if hasattr(module, "unilora_indices_A")]
    losses, residual_norms = [], []
    for _ in range(settings.updates):
        opt.zero_grad(set_to_none=True)
        noisy, timestep, target = backend.training_batch(z, rng)
        if styled is not None:
            with torch.no_grad():
                # Bypass trained adapters for both teacher calls with the same noisy input.
                for module in adapters:
                    module.disable_adapters = True
                try:
                    residual = backend.predict(noisy, timestep, styled) - backend.predict(noisy, timestep, neutral)
                finally:
                    for module in adapters:
                        module.disable_adapters = False
                residual_norms.append(residual.square().mean().sqrt().item())
                target = target + strength * residual
        with torch.autocast(device_type="cuda", dtype=backend.dtype):
            prediction = backend.predict(noisy, timestep, neutral)
            loss = F.mse_loss(prediction, target)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite sender loss")
        loss.backward()
        if theta.grad is None or not torch.isfinite(theta.grad).all():
            raise RuntimeError("Missing or nonfinite UniLoRA gradient")
        opt.step()
        losses.append(loss.item())
    return dict(losses=losses, residual_rms=residual_norms)


def sender(args, backend, manifest, out, identity):
    from unilora_utils import collect_unilora_state_dict, load_unilora_state_dict

    blocked = [row for row in manifest if not Path(row["image"]).is_file()]
    if blocked:
        raise FileNotFoundError(blocked[0]["image"])
    texts = {text for row in manifest for text in (row["caption"], row.get("style_prompt")) if text}
    if args.style_objective == "edited-latent":
        texts.add("")
    cache = backend.embed(sorted(texts))
    torch.manual_seed(args.sender_seed)
    names = backend.inject(args.rank, args.vector_size, args.projection_seed)
    theta = backend.model.unilora_theta_d["default"]
    theta.data = theta.data.float()
    initial = {k: v.clone() for k, v in collect_unilora_state_dict(backend.model).items()}
    previous = None
    for row in manifest:
        record(out / "sender-starts.jsonl", {"job_id": row["job_id"]})
        started = time.perf_counter()
        source = row["image"]
        width = row.get("receiver_width", args.width)
        height = row.get("receiver_height", args.height)
        for value in (width, height):
            if type(value) is not int or not 64 <= value <= 2048 or value % 16:
                raise ValueError("Receiver size must be between 64 and 2048, in multiples of 16")
        source_geometry = source, width, height
        if source_geometry != previous:
            backend.model.to("cpu")
            clear_memory()
            z = backend.latents(row, width, height, args.sender_seed)
            with Image.open(source) as image:
                source_width, source_height = image.size
            source_sha256 = file_sha256(source)
            if row.get("source_sha256", source_sha256) != source_sha256:
                raise ValueError(f"Unexpected source bytes for {row['job_id']}")
            backend.model.to("cuda").train()
            previous = source_geometry
        load_unilora_state_dict(backend.model, initial)
        neutral = [t.cuda() for t in cache[row["caption"]]]
        styled = [t.cuda() for t in cache[row["style_prompt"]]] if row.get("style_prompt") else None
        target = z
        if styled is not None and args.style_objective == "edited-latent":
            target = backend.edit_latent(z, styled, [t.cuda() for t in cache[""]], args)
            styled = None
            backend.vae.to("cuda")
            try:
                with torch.no_grad():
                    preview = backend.render(target, {"height": height, "width": width})
                preview.save(out / f"{row['job_id']}__sender-teacher.png")
            finally:
                backend.vae.to("cpu")
                clear_memory()
        stats = optimize(backend, args, neutral, styled, target, args.style_strength)
        stats["teacher_latent_rms_from_source"] = (target.float() - z.float()).square().mean().sqrt().item()
        vector = collect_unilora_state_dict(backend.model)["unilora_theta_d"].numpy()
        generated = []
        for seed in args.seeds:
            for bits in args.bits:
                path = out / f"{row['job_id']}__s{seed}__q{bits}.vup"
                generated.append(write_packet(path, vector, shared_model=identity,
                                               caption=row["caption"], source_width=source_width,
                                               source_height=source_height, width=width, height=height,
                                               bits=bits, rank=args.rank, projection_seed=args.projection_seed,
                                               seed=seed, denoise_steps=args.denoise_steps))
        result = dict(job_id=row["job_id"], condition=row["condition"], source_sha256=source_sha256,
                      source_id=row["source_id"], packets=generated, elapsed_seconds=time.perf_counter() - started,
                      adapter_targets=len(names), **stats)
        record(out / "sender.jsonl", result)
        print(json.dumps(result), flush=True)


def receiver(args, backend, packets, out, identity):
    from unilora_utils import load_unilora_state_dict

    data = []
    for packet in packets:
        header, vector, info = read_packet(packet)
        if header["shared_model"] != identity:
            raise ValueError(f"Shared model mismatch for {packet.name}")
        data.append((packet, header, vector, info))
    cache = backend.embed(sorted({header["caption"] for _, header, _, _ in data}))
    settings = {(h["rank"], h["size"], h["projection_seed"]) for _, h, _, _ in data}
    if len(settings) != 1:
        raise ValueError("Batch packets by common adapter rank, vector size and projection seed")
    backend.inject(*next(iter(settings)))
    model = backend.model.eval()
    model.unilora_theta_d["default"].data = model.unilora_theta_d["default"].data.float()
    # A 48 GiB runtime keeps the transformer and VAE on GPU for batched receiving.
    model.to("cuda")
    backend.vae.to("cuda")
    failed = False
    with torch.no_grad():
        for packet, header, vector, info in data:
            image_path = out / f"{packet.stem}.png"
            if image_path.exists():
                raise FileExistsError(image_path)
            for attempt in range(1, args.receive_attempts + 1):
                record(out / "receiver-starts.jsonl", {**info, "attempt": attempt})
                started = time.perf_counter()
                try:
                    load_unilora_state_dict(model, {"unilora_theta_d": torch.from_numpy(vector)})
                    z = backend.denoise([t.cuda() for t in cache[header["caption"]]], header)
                    pixels = backend.render(z, header)
                    if pixels.size != (header["width"], header["height"]):
                        raise RuntimeError("Receiver rendered unexpected image dimensions")
                    temporary = image_path.with_suffix(".tmp")
                    pixels.save(temporary, format="PNG")
                    temporary.replace(image_path)
                except Exception as exc:
                    record(out / "receiver.jsonl", {**info, "attempt": attempt, "status": "failed",
                                                   "error": str(exc), "elapsed_seconds": time.perf_counter()-started})
                    clear_memory()
                    if attempt == args.receive_attempts:
                        failed = True
                else:
                    result = {**info, "status": "decoded", "attempt": attempt, "seed": header["seed"],
                              "png": image_path.name, "png_sha256": file_sha256(image_path),
                              "elapsed_seconds": time.perf_counter() - started}
                    record(out / "receiver.jsonl", result)
                    print(json.dumps(result), flush=True)
                    break
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("send", "receive"))
    parser.add_argument("--backend", choices=("qwen-image", "sd-turbo-smoke"), default="qwen-image")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--vaa", type=Path, default=DEFAULT_VAA)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--sd-base", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--packets", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--vector-size", type=int, default=65536)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--projection-seed", type=int, default=0)
    parser.add_argument("--sender-seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--bits", type=int, nargs="+", default=[4, 8, 16, 32])
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.015)
    parser.add_argument("--style-strength", type=float, default=1.0)
    parser.add_argument("--style-objective", choices=("residual", "edited-latent"), default="residual")
    parser.add_argument("--edit-sigma", type=float, default=0.72)
    parser.add_argument("--edit-steps", type=int, default=20)
    parser.add_argument("--edit-guidance", type=float, default=4.0)
    parser.add_argument("--denoise-steps", type=int, default=50)
    parser.add_argument("--receive-attempts", type=int, choices=(1, 2), default=2)
    parser.add_argument("--expected-identity", help="Validate the shared model digest before model loading")
    args = parser.parse_args()
    args.upstream = (args.upstream or args.vaa / "repos/VisionAsAdaptations/image").resolve()
    args.sd_base = (args.sd_base or args.vaa / "work/models/sd-turbo").resolve()
    if args.stage == "send":
        if args.manifest is None or args.packets is not None:
            parser.error("Send requires --manifest")
        if args.style_objective == "edited-latent" and (args.backend != "qwen-image" or
            not (0 < args.edit_sigma < 1 and 2 <= args.edit_steps <= 100 and 1 <= args.edit_guidance <= 10)):
            parser.error("Edited-latent targets require Qwen-Image and valid edit settings")
        manifest = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
        ids = [row["job_id"] for row in manifest]
        if not ids or len(ids) != len(set(ids)) or not all(re.fullmatch(r"[\w-]+", id) for id in ids):
            parser.error("Use unique filesystem-safe job IDs")
    else:
        if args.packets is None or args.manifest is not None:
            parser.error("Receive requires --packets")
        packets = sorted(args.packets.glob("*.vup")) if args.packets.is_dir() else [args.packets]
        if not packets:
            parser.error("No packets found")
    load_upstream(args)
    identity, scope = shared_identity(args.backend, args.model, args.sd_base, args.upstream,
                                      args.vaa / "vaa/onevector.py")
    if args.expected_identity and identity != args.expected_identity:
        raise ValueError("The calculated shared model digest differs from --expected-identity")
    factory = QwenBackend if args.backend == "qwen-image" else SDTurboSmokeBackend
    backend = factory(args)
    args.out.mkdir(parents=True, exist_ok=False)
    record(args.out / "runtime.json", {"identity": identity, "scope": scope,
                                       "settings": {name: str(value) if isinstance(value, Path) else value
                                                    for name, value in vars(args).items()},
                                       "gpu": torch.cuda.get_device_name()})
    if args.stage == "send":
        sender(args, backend, manifest, args.out, identity)
        return 0
    return receiver(args, backend, packets, args.out, identity)


if __name__ == "__main__":
    raise SystemExit(main())
