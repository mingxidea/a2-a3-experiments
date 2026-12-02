"""WebP-conditioned Qwen-Image SDEdit, with a standalone counted packet and resumable batch."""

import argparse
from contextlib import contextmanager
import csv
import hashlib
from importlib.metadata import version
import io
import itertools
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
import time

from PIL import Image, ImageOps, features

from .phase2_packet import canonical_json, file_sha256


NO_STYLE = "No_Style"
CAPTION = "A faithful view of the same subjects, poses, objects, background, and composition."
STYLE_TEMPLATE = "{caption} Render the scene as {description}."
PREFIX = struct.Struct("<4sH")
MAGIC = b"SWP1"
CHECKSUM_BYTES = 32
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}")
SHA256 = re.compile(r"[0-9a-f]{64}")
PACKET_FIELDS = {"source_id", "source_size", "size", "webp_size", "rate_id", "style_code", "registry",
                 "model", "caption", "strength", "steps", "guidance", "seed"}
RESULT_FIELDS = ("source_id", "split", "stratum", "source_path", "source_sha256", "style_id",
                 "condition", "rate_id", "strength", "steps", "seed", "guidance", "source_width",
                 "source_height", "width", "height", "packet_path", "packet_sha256", "packet_bytes",
                 "webp_bytes", "overhead_bytes", "bpp", "webp_bpp", "target_bpp", "png_path", "png_sha256",
                 "status", "timing_encode_s", "timing_decode_s", "error")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic_bytes(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(payload)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path, value):
    atomic_bytes(path, canonical_json(value) + b"\n")


def assert_same_json(path, value):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise ValueError(f"Run settings or inputs have changed: {path}. Use a new directory.")
    else:
        atomic_json(path, value)


@contextmanager
def run_lock(directory):
    """Serialize writes, with kernel release if a worker is interrupted."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".phase3.lock").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def read_styles(path):
    styles = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(styles, dict) or NO_STYLE not in styles or not 2 <= len(styles) <= 100:
        raise ValueError("Style registry requires No_Style and 1 to 99 styled entries")
    if len({style.casefold() for style in styles}) != len(styles):
        raise ValueError("Case-insensitive style IDs must be unique")
    for style, description in styles.items():
        if not ID.fullmatch(style) or not isinstance(description, (str, type(None))):
            raise ValueError(f"Invalid style entry: {style}")
        if style != NO_STYLE and (not description or not description.strip() or len(description) > 1200):
            raise ValueError(f"Style descriptions must be nonempty and at most 1200 characters: {style}")
    return styles


def styled_caption(caption, description):
    description = description.strip().rstrip(".")
    if description.lower().startswith("rendered as "):
        description = description[len("rendered as "):]
    return STYLE_TEMPLATE.format(caption=caption, description=description)


def sources_from_csv(manifest, root, split):
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"source_id", "path", "split", "stratum"}.issubset(reader.fieldnames or ()):
            raise ValueError("Required source columns are source_id,path,split,stratum")
        rows = [row for row in reader if split is None or row["split"] == split]
    if not rows:
        raise ValueError(f"No sources for split {split!r}")
    seen = set()
    sources = []
    for row in rows:
        source_id = row["source_id"]
        if not ID.fullmatch(source_id) or source_id.casefold() in seen:
            raise ValueError(f"Source IDs must be distinct and filesystem safe: {source_id}")
        seen.add(source_id.casefold())
        image = ((root or manifest.parent) / row["path"]).resolve(strict=True)
        checksum = file_sha256(image)
        if row.get("source_sha256") and row["source_sha256"] != checksum:
            raise ValueError(f"Source checksum differs from manifest: {source_id}")
        sources.append(dict(source_id=source_id, source_path=str(image), source_sha256=checksum,
                            split=row["split"], stratum=row["stratum"],
                            caption=(row.get("caption") or "").strip() or CAPTION))
    return sources


def model_identity(args):
    """Fingerprint the local model configuration and weight layout without reading every shard."""
    pipeline = args.upstream / "pipelines/pipeline_qwenimage.py"
    for module in ("transformer", "text_encoder", "vae"):
        if not list((args.model / module).glob("*.safetensors")):
            raise FileNotFoundError(f"Missing local Qwen-Image {module} weights: {args.model}")
    configs = {}
    for path in sorted(args.model.rglob("*")):
        relative = path.relative_to(args.model)
        if not path.is_file() or any(part.startswith(".") for part in relative.parts):
            continue
        label = relative.as_posix()
        if path.suffix == ".safetensors":
            configs[label] = {"bytes": path.stat().st_size}
            if args.hash_weights:
                configs[label]["sha256"] = file_sha256(path)
        elif path.suffix in {".json", ".txt", ".model", ".tiktoken"}:
            configs[label] = file_sha256(path)
    description = {"model_class": "Qwen-Image", "weight_hashes": args.hash_weights,
                   "pipeline_sha256": file_sha256(pipeline), "model_files": configs}
    return digest(canonical_json(description)), description


def validate_header(header):
    if not isinstance(header, dict) or header.keys() != PACKET_FIELDS:
        raise ValueError("Unexpected packet metadata fields")
    for key in ("source_id", "rate_id"):
        if not isinstance(header[key], str) or not ID.fullmatch(header[key]):
            raise ValueError(f"Invalid packet {key}")
    for key in ("registry", "model"):
        if not isinstance(header[key], str) or not SHA256.fullmatch(header[key]):
            raise ValueError(f"Invalid packet {key} fingerprint")
    for key, upper in (("source_size", 32768), ("size", 2048), ("webp_size", 2048)):
        shape = header[key]
        if not isinstance(shape, list) or len(shape) != 2 or not all(type(x) is int and 1 <= x <= upper for x in shape):
            raise ValueError(f"Invalid packet {key}")
    if not isinstance(header["caption"], str) or not 1 <= len(header["caption"].encode("utf-8")) <= 2048:
        raise ValueError("Invalid packet caption")
    if not isinstance(header["style_code"], str) or not re.fullmatch(r"[0-9]{2}", header["style_code"]):
        raise ValueError("Invalid packet style code")
    if type(header["strength"]) not in (float, int) or not 0 < header["strength"] < 1:
        raise ValueError("Invalid packet strength")
    if type(header["guidance"]) not in (float, int) or not 1 <= header["guidance"] <= 10:
        raise ValueError("Invalid packet guidance")
    if type(header["steps"]) is not int or not 2 <= header["steps"] <= 100:
        raise ValueError("Invalid packet step count")
    if type(header["seed"]) is not int or not 0 <= header["seed"] < 2**32:
        raise ValueError("Invalid packet seed")


def frame(header, webp):
    validate_header(header)
    serialized = canonical_json(header)
    body = PREFIX.pack(MAGIC, len(serialized)) + serialized + webp
    return body + hashlib.sha256(body).digest()


def decode_packet(path):
    if path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError(f"Packet too large: {path}")
    data = path.read_bytes()
    if len(data) <= PREFIX.size + CHECKSUM_BYTES:
        raise ValueError(f"Truncated packet: {path}")
    magic, length = PREFIX.unpack_from(data)
    boundary = PREFIX.size + length
    body, checksum = data[:-CHECKSUM_BYTES], data[-CHECKSUM_BYTES:]
    if magic != MAGIC or boundary >= len(body) or hashlib.sha256(body).digest() != checksum:
        raise ValueError(f"Invalid packet framing or checksum: {path}")
    raw = body[PREFIX.size:boundary]
    header = json.loads(raw)
    validate_header(header)
    if raw != canonical_json(header):
        raise ValueError(f"Noncanonical packet metadata: {path}")
    webp = body[boundary:]
    pixels = math.prod(header["source_size"])
    info = dict(packet_bytes=len(data), webp_bytes=len(webp), overhead_bytes=len(data) - len(webp),
                bpp=8 * len(data) / pixels, webp_bpp=8 * len(webp) / pixels, packet_sha256=digest(data))
    return header, webp, info


def rgb_from_webp(webp, header):
    with Image.open(io.BytesIO(webp)) as compressed:
        if compressed.format != "WEBP" or compressed.size != tuple(header["webp_size"]) or compressed.n_frames != 1:
            raise ValueError("Unexpected WebP payload geometry or format")
        return compressed.convert("RGB").resize(tuple(header["size"]), Image.Resampling.BICUBIC)


def scaled_size(size, limit):
    scale = min(1, limit / max(size))
    return tuple(max(1, round(side * scale)) for side in size)


def encode_webp(image, long_edge, quality):
    small = image.resize(scaled_size(image.size, long_edge), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    small.save(buffer, format="WEBP", quality=quality, method=6)
    return buffer.getvalue(), list(small.size)


class TargetRate:
    """Search actual WebP lengths with the complete packet overhead in the budget."""

    def __init__(self, image, max_side):
        self.image = image
        limit = min(max_side, max(image.size))
        self.edges = sorted({min(side, limit) for side in
                             (8, 16, 24, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 320, 384, 512, 768, limit)
                             if side <= limit})
        self.cache = {}

    def sample(self, edge, quality, header):
        key = edge, quality
        if key not in self.cache:
            self.cache[key] = encode_webp(self.image, edge, quality)
        payload, size = self.cache[key]
        overhead = PREFIX.size + CHECKSUM_BYTES + len(canonical_json(dict(header, webp_size=size)))
        return len(payload) + overhead, edge, payload, size

    def pick(self, target, header):
        budget = math.floor(target * math.prod(self.image.size) / 8)
        neutral = [self.sample(edge, 45, header) for edge in self.edges]
        best = min(neutral, key=lambda item: (item[0] > budget, abs(item[0] - budget), -item[1]))
        closest = sorted(neutral, key=lambda item: abs(item[0] - budget))[:4]
        for _, edge, _, _ in closest:
            if 0 <= budget - best[0] <= max(1, budget * 0.01):
                break
            lo, hi = 8, 90
            probes = {lo, hi, 45}
            while lo <= hi:
                quality = (lo + hi) // 2
                probes.add(quality)
                if self.sample(edge, quality, header)[0] <= budget:
                    lo = quality + 1
                else:
                    hi = quality - 1
            probes.update(range(max(8, hi - 2), min(90, lo + 2) + 1))
            actual = [self.sample(edge, quality, header) for quality in sorted(probes)]
            best = min([best, *actual], key=lambda item: (item[0] > budget, abs(item[0] - budget), -item[1]))
        return best[2], best[3]


def pack(args, sources, styles, model):
    codec = {"upscaling": "Pillow bicubic", "downscaling": "Pillow Lanczos", "webp_method": 6,
             "pillow": version("Pillow"), "libwebp": features.version("webp"), "fallback_caption": CAPTION,
             "style_template": STYLE_TEMPLATE, "model_fingerprint": model,
             "target_rate_search": "nearest actual packet below budget, tune WebP q8-90, no padding",
             "rates": args.rates, "strengths": args.strengths, "steps": args.steps,
             "guidance": args.guidance, "base_seed": args.seed, "max_side": args.max_side,
             "styles": styles}
    assert_same_json(args.out / "encode-config.json", dict(codec=codec, sources=sources))
    registry = digest(canonical_json(styles))
    for source in sources:
        source_id = source["source_id"]
        seed = int(digest(f"{args.seed}:{source_id}".encode())[:8], 16)
        with Image.open(source["source_path"]) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        rate_search = None
        for rate in args.rates:
            rate_name = rate["id"]
            rate_key = f"{source_id}__{rate_name}"
            index_path = args.out / "encoded" / f"{rate_key}.json"
            index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else None
            if index and all((args.out / "packets" / name).is_file() and
                             file_sha256(args.out / "packets" / name) == checksum
                             for name, checksum in index["packets"].items()):
                continue
            started = time.perf_counter()
            base = dict(source_id=source_id, source_size=list(image.size), size=list(scaled_size(image.size, args.max_side)),
                        rate_id=rate_name, registry=registry, model=model, caption=source["caption"],
                        guidance=args.guidance, steps=args.steps, seed=seed)
            target = rate.get("target_bpp")
            if target is None:
                webp, small = encode_webp(image, rate["long_edge"], rate["quality"])
            else:
                if rate_search is None:
                    rate_search = TargetRate(image, args.max_side)
                sigma = max(args.strengths, key=lambda value: len(canonical_json(value)))
                webp, small = rate_search.pick(target, dict(base, strength=sigma, style_code="00"))
            base["webp_size"] = small
            packets = {}
            for sigma, (code, style) in itertools.product(args.strengths, enumerate(sorted(styles))):
                name = f"{rate_key}__s{sigma}__{style}.swp"
                payload = frame(dict(base, strength=sigma, style_code=f"{code:02d}"), webp)
                atomic_bytes(args.out / "packets" / name, payload)
                packets[name] = digest(payload)
            atomic_json(index_path, {"source": source, "packets": packets, "target_bpp": target,
                                     "timing_encode_s": time.perf_counter() - started})


class Qwen:
    def __init__(self, model, upstream, styles, requested):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Qwen SDEdit requires an NVIDIA CUDA runtime")
        sys.path.insert(0, str(upstream.resolve()))
        from pipelines.pipeline_qwenimage import QwenImagePipeline

        class CudaPipeline(QwenImagePipeline):
            @property
            def _execution_device(self):
                return torch.device("cuda")

        self.torch = torch
        self.dtype = torch.bfloat16
        torch.backends.cuda.matmul.allow_tf32 = False
        self.pipe = CudaPipeline.from_pretrained(str(model), torch_dtype=self.dtype, local_files_only=True)
        self.pipe.text_encoder.to("cuda").eval()
        self.embedding = {}
        with torch.inference_mode():
            self.embedding["negative"] = self.embed("")
            for caption, style in requested:
                prompt = caption if style == NO_STYLE else styled_caption(caption, styles[style])
                self.embedding[caption, style] = tuple(value.cpu() if torch.is_tensor(value) else value
                                                        for value in self.embed(prompt))
        self.pipe.text_encoder = None
        torch.cuda.empty_cache()
        self.transformer = self.pipe.transformer.to("cuda").eval()
        self.vae = self.pipe.vae.to("cuda").eval()
        self.input_key = None

    def embed(self, prompt):
        embed, mask = self.pipe.encode_prompt(prompt=prompt, device="cuda", max_sequence_length=512)
        return embed, mask, mask.sum(dim=1).tolist()

    def prepare(self, image, seed):
        import numpy as np

        torch, dtype = self.torch, self.dtype
        width, height = image.size
        block = 2 * self.pipe.vae_scale_factor
        padded_width = max(32, math.ceil(width / block) * block)
        padded_height = max(32, math.ceil(height / block) * block)
        pad = ((0, padded_height - height), (0, padded_width - width), (0, 0))
        array = np.pad(np.asarray(image), pad, mode="edge")
        pixels = torch.from_numpy(array).permute(2, 0, 1)[None, :, None].to(device="cuda", dtype=dtype)
        latent = self.vae.encode(pixels / 127.5 - 1).latent_dist.mode()
        self.mean = latent.new_tensor(self.vae.config.latents_mean).view(1, -1, 1, 1, 1)
        self.std = latent.new_tensor(self.vae.config.latents_std).view(1, -1, 1, 1, 1)
        self.latent = self.pipe._pack_latents((latent - self.mean) / self.std, 1, latent.shape[1],
                                               latent.shape[-2], latent.shape[-1])
        rng = torch.Generator(device="cuda").manual_seed(seed)
        self.noise = torch.randn(self.latent.shape, dtype=dtype, device="cuda", generator=rng)
        self.shapes = [[(1, padded_height // block, padded_width // block)]]
        self.padded = (padded_height, padded_width)

    def predict(self, latent, timestep, embedding):
        embed, mask, lengths = embedding
        return self.transformer(hidden_states=latent, timestep=timestep, encoder_hidden_states=embed,
                                encoder_hidden_states_mask=mask, img_shapes=self.shapes,
                                txt_seq_lens=lengths, return_dict=False)[0].float()

    def render(self, image, header, style, content_key):
        torch = self.torch
        with torch.inference_mode():
            if self.input_key != content_key:
                self.prepare(image, header["seed"])
                self.input_key = content_key
            sigma, steps, guidance = (header[key] for key in ("strength", "steps", "guidance"))
            embedding = tuple(value.cuda() if torch.is_tensor(value) else value
                              for value in self.embedding[header["caption"], style])
            grid = torch.linspace(sigma, 0, steps + 1, device="cuda")
            latent = ((1 - sigma) * self.latent + sigma * self.noise).to(self.dtype)
            for now, after in zip(grid[:-1], grid[1:]):
                timestep = now.reshape(1).to(self.dtype)
                cond = self.predict(latent, timestep, embedding)
                if guidance != 1:
                    uncond = self.predict(latent, timestep, self.embedding["negative"])
                    guided = uncond + guidance * (cond - uncond)
                    cond = guided * (cond.norm(dim=-1, keepdim=True) / guided.norm(dim=-1, keepdim=True).clamp_min(1e-6))
                latent = (latent.float() + (after - now) * cond).to(self.dtype)
            if not torch.isfinite(latent).all():
                raise RuntimeError("Nonfinite Qwen SDEdit latent")
            unpacked = self.pipe._unpack_latents(latent, *self.padded, self.pipe.vae_scale_factor)
            decoded = self.vae.decode(unpacked * self.std + self.mean, return_dict=False)[0][:, :, 0]
            pixels = self.pipe.image_processor.postprocess(decoded, output_type="pil")[0]
            return pixels.crop((0, 0, image.width, image.height))


def packet_jobs(args, styles, model):
    root = args.packets if args.packets.is_dir() else args.packets.parent
    paths = sorted(root.glob("*.swp")) if args.packets.is_dir() else [args.packets]
    registry = digest(canonical_json(styles))
    style_ids = sorted(styles)
    encoded = root.parent / "encoded"
    run_metadata = {}
    jobs = []
    direct_groups = set()
    for path in paths:
        header, webp, info = decode_packet(path)
        code = int(header["style_code"])
        if header["registry"] != registry or code >= len(style_ids) or header["model"] != model:
            raise ValueError(f"Shared decoding registry or model mismatch: {path}")
        style = style_ids[code]
        if args.conditions and style not in args.conditions:
            continue
        if args.source_ids and header["source_id"] not in args.source_ids:
            continue
        if args.rate_ids and header["rate_id"] not in args.rate_ids:
            continue
        if args.select_strengths and header["strength"] not in args.select_strengths:
            continue
        rate_key = (header["source_id"], header["rate_id"])
        if rate_key not in run_metadata:
            index = encoded / f"{'__'.join(rate_key)}.json"
            run_metadata[rate_key] = json.loads(index.read_text(encoding="utf-8")) if index.exists() else None
        metadata = run_metadata[rate_key]
        if metadata and metadata["packets"].get(path.name) != info["packet_sha256"]:
            raise ValueError(f"Packet does not match its sender index: {path}")
        result = {key: header[key] for key in ("source_id", "rate_id", "strength", "guidance", "seed", "steps")}
        if metadata:
            result.update({key: metadata["source"][key] for key in ("split", "stratum", "source_path", "source_sha256")})
            result.update({key: metadata[key] for key in ("target_bpp", "timing_encode_s")})
        result.update(info, style_id=style, condition="no_style" if style == NO_STYLE else "styled",
                      source_width=header["source_size"][0], source_height=header["source_size"][1],
                      width=header["size"][0], height=header["size"][1],
                      packet_path=os.path.relpath(path, args.out).replace(os.sep, "/"))
        jobs.append((path.stem, header, webp, result))
        if args.direct_webp and style == NO_STYLE and rate_key not in direct_groups:
            direct_groups.add(rate_key)
            direct = dict(result, condition="direct_webp", strength=None, steps=None, guidance=None, seed=None)
            jobs.append((f"{'__'.join(rate_key)}__direct_webp", header, webp, direct))
    if not jobs:
        raise ValueError("No packets match the specified filters")
    return jobs


def export_results(out):
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((out / "records").glob("*.json"))]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=RESULT_FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(out / "results.csv", buffer.getvalue().encode("utf-8"))


def needs_render(out, job):
    name, _, _, result = job
    record = out / "records" / f"{name}.json"
    if not record.exists():
        return True
    previous = json.loads(record.read_text(encoding="utf-8"))
    # The optional direct reference can be produced from any strength of the same content stream.
    invariant = ("source_id", "rate_id", "webp_bytes", "split", "stratum", "source_sha256")
    if result["condition"] != "direct_webp":
        invariant += ("packet_sha256", "strength", "style_id", "seed", "steps")
    if any(previous.get(key) != result.get(key) for key in invariant):
        raise ValueError(f"Existing receiver record belongs to another job: {record}")
    png = out / "decoded" / f"{name}.png"
    return previous.get("status") != "decoded" or not png.is_file() or file_sha256(png) != previous.get("png_sha256")


def receive(args, styles, identity, model_config):
    jobs = [job for job in packet_jobs(args, styles, identity) if needs_render(args.out, job)]
    neural = {(header["caption"], result["style_id"]) for _, header, _, result in jobs
              if result["condition"] != "direct_webp"}
    if neural:
        import torch

        configuration = {"model": model_config, "model_fingerprint": identity, "engine_sha256": file_sha256(Path(__file__)),
                         "decoder": "Qwen-Image guided flow-matching SDEdit, linear sigma Euler",
                         "dtype": "bfloat16", "vae_encoder": "posterior mode", "padding": "replicate edges, crop after decoding",
                         "negative_prompt": "", "positive_prompt_template": STYLE_TEMPLATE,
                         "style_registry": styles, "pillow": version("Pillow"), "libwebp": features.version("webp"),
                         "libraries": {name: version(name) for name in ("torch", "diffusers", "transformers", "numpy")},
                         "torch_cuda": torch.version.cuda, "device": torch.cuda.get_device_name()}
        assert_same_json(args.out / "decode-config.json", configuration)
        print(f"Loading Qwen-Image, preparing {len(neural)} text conditions for {len(jobs)} jobs", flush=True)
        started = time.perf_counter()
        backend = Qwen(args.model, args.upstream, styles, sorted(neural))
        print(f"Qwen-Image loaded in {time.perf_counter() - started:.2f} s", flush=True)
    failures = 0
    try:
        for name, header, webp, result in jobs:
            started = time.perf_counter()
            try:
                image = rgb_from_webp(webp, header)
                if result["condition"] != "direct_webp":
                    image = backend.render(image, header, result["style_id"], (digest(webp), *header["size"], header["seed"]))
                if image.size != tuple(header["size"]):
                    raise RuntimeError(f"Unexpected reconstruction dimensions: {image.size}")
                buffer = io.BytesIO()
                image.save(buffer, format="PNG")
                png_bytes = buffer.getvalue()
                relative = f"decoded/{name}.png"
                atomic_bytes(args.out / relative, png_bytes)
                result.update(status="decoded", png_path=relative, png_sha256=digest(png_bytes))
            except Exception as error:
                result.update(status="failed", error=f"{type(error).__name__}: {error}")
                failures += 1
                if neural:
                    backend.input_key = None
                    backend.torch.cuda.empty_cache()
            result["timing_decode_s"] = time.perf_counter() - started
            atomic_json(args.out / "records" / f"{name}.json", result)
            print(f"{result['status']} {name} {result['bpp']:.6f} bpp {result['timing_decode_s']:.2f} s "
                  f"{result.get('error', '')}", flush=True)
    finally:
        export_results(args.out)
    return 1 if failures else 0


def parse_rate(value, index):
    name = f"r{index:02d}"
    size, delimiter, quality = value.partition(":")
    if size == "bpp" or not delimiter:
        target = float(quality if delimiter else size)
        if not 0 < target <= 32:
            raise ValueError(f"Invalid target rate: {value}")
        return {"id": name, "target_bpp": target}
    long_edge, quality = int(size), int(quality)
    if not 8 <= long_edge <= 2048 or not 0 <= quality <= 100:
        raise ValueError(f"Invalid WebP settings: {value}")
    return {"id": name, "long_edge": long_edge, "quality": quality}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pack", "decode", "run"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True, help="VisionAsAdaptations image code root")
    parser.add_argument("--hash-weights", action="store_true", help="Include SHA-256 for every model weight file")
    parser.add_argument("--styles", type=Path, required=True, help="JSON style ID to style prompt description")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="CSV source_id,path,split,stratum[,caption,source_sha256]")
    parser.add_argument("--source-root", type=Path, help="Base for relative source paths, defaults to the CSV's directory")
    parser.add_argument("--split", help="Encode the specified data split")
    parser.add_argument("--packets", type=Path, help="Directory or single packet for independent decoding")
    parser.add_argument("--rates", nargs="+", default=["96:20", "160:35", "256:55"],
                        metavar="LONG_EDGE:QUALITY or bpp:TARGET", help="Presets or target bpp, numbered r01, r02, etc.")
    parser.add_argument("--strengths", nargs="+", type=float, default=[0.5, 0.72])
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--guidance", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-side", type=int, default=512)
    parser.add_argument("--conditions", "--style-ids", nargs="+", help="Decode these styles and No_Style for pairing")
    parser.add_argument("--source-ids", nargs="+", help="Decode only these source IDs")
    parser.add_argument("--rate-ids", nargs="+", help="Decode only these rate IDs")
    parser.add_argument("--select-strengths", type=float, nargs="+", help="Decode only these strengths")
    parser.add_argument("--direct-webp", action="store_true", help="Save an upscaled WebP reference for each source/rate")
    args = parser.parse_args()
    if args.stage != "decode" and (args.manifest is None or args.packets is not None):
        parser.error("pack and run require --manifest and use --out/packets")
    if args.stage == "decode" and args.packets is None:
        parser.error("decode requires --packets")
    if not (2 <= args.steps <= 100 and 1 <= args.guidance <= 10 and 32 <= args.max_side <= 2048
            and 0 <= args.seed < 2**32 and all(0 < sigma < 1 for sigma in args.strengths)
            and len(set(args.strengths)) == len(args.strengths)):
        parser.error("Invalid strength, inference, or receiver geometry settings")
    try:
        args.rates = [parse_rate(value, index) for index, value in enumerate(args.rates, 1)]
    except ValueError as error:
        parser.error(str(error))
    args.out = args.out.resolve()
    args.model = args.model.resolve(strict=True)
    args.upstream = args.upstream.resolve(strict=True)
    styles = read_styles(args.styles)
    if args.conditions:
        invalid = set(args.conditions) - styles.keys()
        if invalid:
            parser.error(f"Unknown conditions: {', '.join(sorted(invalid))}")
        args.conditions = set(args.conditions) | {NO_STYLE}
    with run_lock(args.out):
        identity, config = model_identity(args)
        if args.stage != "decode":
            sources = sources_from_csv(args.manifest, args.source_root, args.split)
            pack(args, sources, styles, identity)
            print(f"Prepared {len(sources)} sources and {len(args.rates)} rate settings in {args.out / 'packets'}", flush=True)
            if args.stage == "pack":
                return 0
            args.packets = args.out / "packets"
        else:
            args.packets = args.packets.resolve(strict=True)
        return receive(args, styles, identity, config)


if __name__ == "__main__":
    raise SystemExit(main())
