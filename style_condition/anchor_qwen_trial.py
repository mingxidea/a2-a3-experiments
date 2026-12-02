"""Compare real u200 UniLoRA packets under a neutral, source-WebP Qwen receiver."""

import argparse
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import re
import struct
import tempfile
import time

import numpy as np
from PIL import Image, ImageOps

from . import phase2_codec as codec
from .phase2_packet import file_sha256, read_packet, write_packet
from .phase3_cloud import assert_same_json, atomic_bytes, atomic_json, encode_webp, run_lock


SHARED = "62f120a5a3452ec6a7f5a6fba1890f3cd2e33776e613e881e1c78078047bc531"
DEVELOPMENT = ("155451", "372203", "380913")
RECHECK = ("231125", "379533", "527960")
STRENGTHS = (45, 70)
ANCHOR_EDGE, ANCHOR_QUALITY = 192, 45
PREFIX = struct.Struct("<4sHB")
MAGIC = b"VAW1"
GAIN_PREFIX = struct.Struct("<4sHBB")
GAIN_MAGIC = b"VAW2"
GAINS = (1, 2, 4, 8, 16, 32, 64)
FIXED = {"shared_model": SHARED, "rank": 4, "bits": 8, "size": 4096, "projection_seed": 0,
         "seed": 42, "denoise_steps": 20}
REFERENCE = {"rank": 1, "size": 32768, "denoise_steps": 30}
SAFE_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}")


def digest(data):
    return sha256(data).hexdigest()


def require(test, message):
    if not test:
        raise ValueError(message)


def frame(packet, anchor, sigma, gain=None):
    require(type(sigma) is int and 1 <= sigma <= 99, "Invalid starting sigma")
    require(gain is None or type(gain) is int and gain in GAINS, "Invalid shared adapter gain")
    prefix = PREFIX.pack(MAGIC, len(packet), sigma) if gain is None else GAIN_PREFIX.pack(GAIN_MAGIC, len(packet), sigma, gain)
    body = prefix + packet + anchor
    return body + sha256(body).digest()


def envelope_parts(data):
    magic, length, sigma = PREFIX.unpack_from(data)
    gain = None
    prefix_bytes = PREFIX.size
    if magic == GAIN_MAGIC:
        _, _, _, gain = GAIN_PREFIX.unpack_from(data)
        prefix_bytes = GAIN_PREFIX.size
    boundary = prefix_bytes + length
    require(magic in (MAGIC, GAIN_MAGIC) and (gain is None or gain in GAINS)
            and prefix_bytes < boundary < len(data) - 32 and 1 <= sigma <= 99
            and sha256(data[:-32]).digest() == data[-32:], "Invalid VAW envelope framing or checksum")
    return data[prefix_bytes:boundary], data[boundary:-32], sigma, gain, prefix_bytes + 32


def read_anchor_packet(path):
    require(PREFIX.size + 32 < path.stat().st_size <= 65536, f"Invalid packet length: {path}")
    data = path.read_bytes()
    packet, webp, sigma, gain, overhead = envelope_parts(data)
    with tempfile.TemporaryDirectory() as tmp:
        inner = Path(tmp) / "adapter.vup"
        inner.write_bytes(packet)
        header, vector, meta = read_packet(inner)
    require(any(all(header[k] == v for k, v in (FIXED | profile).items()) for profile in ({}, REFERENCE)),
            f"Unexpected Qwen/adapter protocol: {path}")
    expected = (header["width"], header["height"])
    with Image.open(BytesIO(webp)) as encoded:
        require(encoded.format == "WEBP" and encoded.n_frames == 1
                and 1 <= max(encoded.size) <= 512, f"Bad spatial anchor: {path}")
        anchor_size = list(encoded.size)
        anchor = encoded.convert("RGB").resize(expected, Image.Resampling.BICUBIC)
    pixels = header["source_width"] * header["source_height"]
    info = {"packet_sha256": digest(data), "packet_bytes": len(data), "bpp": 8 * len(data) / pixels,
            "vup_sha256": meta["sha256"], "vup_bytes": len(packet), "vup_bpp": meta["bpp"],
            "webp_sha256": digest(webp), "webp_size": anchor_size, "webp_bytes": len(webp),
            "webp_bpp": 8 * len(webp) / pixels, "envelope_bytes": overhead,
            "source_pixels": pixels, "sigma": sigma, "width": expected[0], "height": expected[1],
            "steps": header["denoise_steps"], "seed": header["seed"]}
    if gain is not None:
        info["adapter_gain"] = gain
    return header, vector, anchor, info


def make_inputs(history, inputs, mapping):
    manifest = history / "inputs/manifest.json"
    historic = json.loads(manifest.read_bytes())
    fit = json.loads((history / "fit/run.json").read_bytes())
    require(fit["shared_model"] == historic["shared_model"] == SHARED
            and fit["manifest_sha256"] == file_sha256(manifest), "Historical sender provenance differs")
    jobs = {row["job_id"]: row for row in historic["jobs"]}
    labels, queue = [], []
    with run_lock(inputs):
        for partition, sources in (("development", DEVELOPMENT), ("recheck", RECHECK)):
            for suffix in sources:
                source_id = f"coco-val2017-000000{suffix}"
                rows = [jobs[f"{source_id}-{arm}"] for arm in ("No_Style", "Pop_Art")]
                row = rows[0]
                source = history / "inputs" / row["image"]
                source_size = (row["source_width"], row["source_height"])
                require(file_sha256(source) == row["source_sha256"], f"Wrong original image: {source}")
                with Image.open(source) as rgb:
                    require(rgb.size == source_size and rgb.format == "JPEG"
                            and rgb.getexif().get(274, 1) == 1, f"Wrong original geometry: {source}")
                    webp, _ = encode_webp(rgb.convert("RGB"), ANCHOR_EDGE, ANCHOR_QUALITY)
                for sigma in STRENGTHS:
                    pair = []
                    for member in rows:
                        job, role = member["job_id"], member["condition"]
                        require(all(member[k] == row[k] for k in ("source_id", "source_sha256", "caption", "image")),
                                f"Paired source inputs differ: {job}")
                        vup = history / "fit/packets/u200" / f"{job}__s42__q8.vup"
                        evidence = json.loads((history / "fit/checkpoints/u200" / f"{job}.json").read_bytes())
                        packet = frame(vup.read_bytes(), webp, sigma)
                        identifier = digest(packet)
                        path = inputs / "packets" / f"{identifier}.vaw"
                        if not path.exists():
                            atomic_bytes(path, packet)
                        header, _, _, meta = read_anchor_packet(path)
                        require(identifier == meta["packet_sha256"] and evidence["updates"] == 200
                                and evidence["job_id"] == job
                                and evidence["packet"]["sha256"] == meta["vup_sha256"]
                                and header["caption"] == row["caption"]
                                and (header["source_width"], header["source_height"]) == source_size
                                and (header["width"], header["height"]) == (row["receiver_width"], row["receiver_height"]),
                                f"Historical u200 inputs differ: {job}")
                        labels.append({"source_id": source_id, "partition": partition, "condition": role, **meta})
                        pair.append(identifier)
                    # Either packet gives the same anchor-only result when its vector is disabled.
                    for identifier in sorted(pair):
                        queue.append({"partition": partition, "packet_sha256": identifier,
                                      "include_disabled": identifier == min(pair), "sigma": sigma})
        assert_same_json(inputs / "queue.json", queue)
        assert_same_json(mapping, {"anchor_webp_long_edge": ANCHOR_EDGE, "anchor_webp_quality": ANCHOR_QUALITY,
                                   "historical_fit_run_sha256": file_sha256(history / "fit/run.json"),
                                   "historical_manifest_sha256": file_sha256(manifest),
                                   "development": list(DEVELOPMENT), "recheck": list(RECHECK), "packets": labels})
    print(f"Verified {len(labels)} packets with a real JPEG-derived WebP anchor and byte-identical u200 VUP.", flush=True)


def load_queue(inputs, partition, sigma):
    rows = json.loads((inputs / "queue.json").read_bytes())
    require(len(rows) == 24 and len({r["packet_sha256"] for r in rows}) == 24, "Expected 24 unique envelopes")
    selected = [r for r in rows if r["partition"] == partition and (sigma is None or r["sigma"] == sigma)]
    expected = 6 if sigma is not None else 12
    require(len(selected) == expected and sum(r["include_disabled"] for r in selected) * 2 == expected,
            "Incomplete partition or ablation selection")
    result = []
    for r in selected:
        identifier = r["packet_sha256"]
        require(len(identifier) == 64 and all(v in "0123456789abcdef" for v in identifier), "Bad packet ID")
        header, vector, anchor, meta = read_anchor_packet(inputs / "packets" / f"{identifier}.vaw")
        require(meta["packet_sha256"] == identifier and meta["sigma"] == r["sigma"], "Queue packet mismatch")
        result.append((r["include_disabled"], header, vector, anchor, meta))
    return result


class AnchorQwen(codec.QwenBackend):
    """Original UniLoRA transformer with the historical flow-matching SDEdit trajectory."""

    def encode_image(self, rgb):
        torch = codec.torch
        width, height = rgb.size
        block = 2 * self.pipe.vae_scale_factor
        require(width % block == height % block == 0, "Receiver dimensions are incompatible with Qwen VAE")
        pixels = torch.from_numpy(np.array(rgb)).permute(2, 0, 1)[None, :, None].to("cuda", self.dtype)
        latent = self.vae.encode(pixels / 127.5 - 1).latent_dist.mode()
        mean = latent.new_tensor(self.vae.config.latents_mean).view(1, -1, 1, 1, 1)
        std = latent.new_tensor(self.vae.config.latents_std).view(1, -1, 1, 1, 1)
        self.shapes = [[(1, height // block, width // block)]]
        return self.pipe._pack_latents((latent - mean) / std, 1, latent.shape[1], latent.shape[-2], latent.shape[-1])

    def prepare_anchor(self, rgb, seed):
        torch = codec.torch
        z = self.encode_image(rgb)
        generator = torch.Generator(device="cuda").manual_seed(seed)
        noise = torch.randn(z.shape, device="cuda", dtype=self.dtype, generator=generator)
        return z, noise

    def flow_grid(self, sigma, steps, anchor):
        return codec.torch.linspace(sigma, 0, steps + 1, device=anchor.device)

    def trajectory(self, anchor, noise, sigma, header, embedding):
        torch = codec.torch
        grid = self.flow_grid(sigma, header["denoise_steps"], anchor)
        latent = ((1 - sigma) * anchor + sigma * noise).to(self.dtype)
        states = [latent]
        for now, after in zip(grid[:-1], grid[1:]):
            velocity = self.predict(latent, now.reshape(1).to(self.dtype), embedding)
            latent = (latent.float() + (after - now) * velocity).to(self.dtype)
            states.append(latent)
        require(torch.isfinite(latent).all().item(), "Nonfinite anchored UniLoRA latent")
        return grid, states

    def draw(self, anchor, header, vector, sigma, embedding, enabled, gain):
        torch = codec.torch
        with torch.inference_mode():
            z, noise = self.prepare_anchor(anchor, header["seed"])
            codec.onevector.load(self.model, {"unilora_theta_d": torch.from_numpy(vector)})
            codec.onevector.enable(self.model, enabled)
            codec.onevector.set_strength(self.model, gain)
            _, states = self.trajectory(z, noise, sigma, header, embedding)
            return self.render(states[-1], header)


def settings(args, jobs):
    return {"partition": args.partition, "sigma": args.sigma, "cfg": 1,
            "trajectory": "linear partial-noise flow Euler", "adapter_gain": 1,
            "caption_type": "same neutral content caption embedded in the u200 VUP",
            "queue_sha256": file_sha256(args.inputs / "queue.json"),
            "lock_sha256": file_sha256(args.lock) if args.lock else None,
            "planned_outputs": sum(1 + enabled for enabled, *_ in jobs)}


def image_receipt(path, meta, enabled):
    with Image.open(path) as image:
        require(image.format == "PNG" and image.size == (meta["width"], meta["height"]), f"Bad PNG: {path}")
        rgb = digest(image.convert("RGB").tobytes())
    # A disabled result is an ablation of the counted packet, not a competing encoder.
    return {**meta, "enabled": enabled, "image": f"receive/{path.name}",
            "png_sha256": file_sha256(path), "rgb_sha256": rgb}


def read_results(args, jobs, draw=None):
    records = []
    for disabled, header, vector, anchor, meta in jobs:
        for enabled in ((True, False) if disabled else (True,)):
            prefix = meta["packet_sha256"]
            base = args.out / "receive" / f"{prefix}{'' if enabled else '-disabled'}.png"
            receipt = base.with_suffix(".json")
            if receipt.exists():
                record = image_receipt(base, meta, enabled)
                require(record == json.loads(receipt.read_bytes()), f"Result receipt differs: {base}")
            else:
                require(draw is not None, f"Missing receiver result: {base}")
                started = time.perf_counter()
                image = draw(anchor, header, vector, meta["sigma"] / 100, enabled, meta.get("adapter_gain", 1))
                stream = BytesIO()
                image.save(stream, format="PNG")
                atomic_bytes(base, stream.getvalue())
                record = image_receipt(base, meta, enabled)
                atomic_json(receipt, record)
                print(getattr(args, "partition", "fitted"), prefix[:12], meta["sigma"], enabled,
                      f"{time.perf_counter() - started:.2f}s", flush=True)
            records.append(record)
    return records


def write_index(path, records):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
    atomic_bytes(path, stream.getvalue().encode("utf-8"))


def receive(args, jobs):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_TF="0")
    codec.load_upstream(args)
    identity, _ = codec.shared_identity("qwen-image", args.model, None, args.upstream, args.vaa / "vaa/onevector.py")
    require(identity == SHARED, "Shared Qwen/UniLoRA model identity differs")
    torch = codec.torch
    with run_lock(args.out):
        assert_same_json(args.out / "protocol.json", settings(args, jobs))
        assert_same_json(args.out / "runtime.json", {"shared_model": identity, "module_sha256": file_sha256(__file__),
                         "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "cuda": torch.version.cuda})
        backend = None

        def draw(anchor, header, vector, sigma, enabled, gain):
            nonlocal backend, embeddings
            if backend is None:
                backend = AnchorQwen(args)
                embeddings = backend.embed(sorted({h["caption"] for _, h, *_ in jobs}))
                torch.manual_seed(42)
                backend.inject(4, 4096, 0)
                backend.model.to("cuda").eval()
                backend.vae.to("cuda")
            prompt = [tensor.cuda() for tensor in embeddings[header["caption"]]]
            return backend.draw(anchor, header, vector, sigma, prompt, enabled, gain)

        embeddings = {}
        write_index(args.out / "measurements.csv", read_results(args, jobs, draw))


def locked_sigma(args):
    if args.partition == "development":
        require(args.lock is None, "Development grid does not use a selection lock")
        return None
    require(args.lock is not None, "Recheck requires a development selection lock")
    lock = json.loads(args.lock.read_bytes())
    require(lock["queue_sha256"] == file_sha256(args.inputs / "queue.json") and lock["sigma"] in STRENGTHS,
            "Selection lock refers to a different trial")
    return lock["sigma"]


def verify(args, jobs):
    require(json.loads((args.out / "protocol.json").read_bytes()) == settings(args, jobs), "Result protocol differs")
    records = read_results(args, jobs)
    with (args.out / "measurements.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(rows == [{key: str(value) for key, value in r.items()} for r in records], "Result index differs")
    print(f"Verified {len(records)} receiver PNGs, RGB digests, total bpp, and packet receipts.", flush=True)


def save_png(path, image):
    stream = BytesIO()
    image.save(stream, format="PNG")
    atomic_bytes(path, stream.getvalue())


def prepare_fit(args):
    from .spatial_teachers import build_target

    rows = json.loads((args.history / "inputs/manifest.json").read_bytes())["jobs"]
    mapping = json.loads(args.mapping.read_bytes())["packets"]
    records = []
    for item in mapping:
        job = next(r for r in rows if r["source_id"] == item["source_id"] and r["condition"] == item["condition"])
        original = args.history / "inputs" / job["image"]
        require(file_sha256(original) == job["source_sha256"], f"Historical original differs: {original}")
        identifier = item["packet_sha256"]
        size = (item["width"], item["height"])
        name = f"targets/{job['job_id']}.png"
        with Image.open(original) as image:
            image = image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
            target = build_target(image, "Pop_Art") if item["condition"] == "Pop_Art" else image
            save_png(args.out / name, target)
        records.append({"packet_sha256": identifier, "target": name, "target_sha256": file_sha256(args.out / name),
                        "source_sha256": job["source_sha256"], "source_id": item["source_id"],
                        "condition": item["condition"], "partition": item["partition"], "sigma": item["sigma"]})
    assert_same_json(args.out / "teacher-jobs.json", records)
    print(f"Prepared {len({job['target'] for job in records})} sender-only aligned teacher PNGs.", flush=True)


def read_neutral_manifest(path):
    data = path.read_text(encoding="utf-8-sig")
    rows = json.loads(data) if data.lstrip().startswith("[") else [json.loads(line) for line in data.splitlines() if line.strip()]
    index = {row["source_id"]: row for row in rows}
    require(len(rows) == len(index) and all(SAFE_ID.fullmatch(s) for s in index), "Nonunique or unsafe source ID")
    return index


def source_geometry(row, size):
    limit = min(768, max(size))
    default = [max(64, round(side * limit / max(size) / 16) * 16) for side in size]
    return row.get("receiver_width", default[0]), row.get("receiver_height", default[1])


def prepare_native(args):
    """Prepare sender-only fitting inputs for reviewed neutral captions and arbitrary style sets."""
    from .spatial_teachers import build_target, SUPPORTED_STYLES

    rows = read_neutral_manifest(args.manifest)
    overrides = read_neutral_manifest(args.caption_overrides) if args.caption_overrides else {}
    selection = args.source or list(rows)
    conditions = ("No_Style", *dict.fromkeys(args.style))
    refs = dict(item.split("=", 1) for item in args.neutral_packet)
    require(len(refs) == len(args.neutral_packet) and refs.keys() <= rows.keys(), "Invalid historical packet overrides")
    require(len(selection) == len(set(selection)) and set(selection) <= rows.keys(), "Unknown or duplicate sources")
    require(set(conditions[1:]) <= set(SUPPORTED_STYLES), "Unsupported spatial teacher style")
    jobs, evidence = [], []
    with run_lock(args.out):
        for source_id in selection:
            row = rows[source_id]
            override = overrides.get(source_id, row)
            require(override["source_sha256"] == row["source_sha256"], f"Caption refers to another source: {source_id}")
            source = (args.source_root / row.get("image", row.get("path"))).resolve()
            require(args.source_root in source.parents and file_sha256(source) == row["source_sha256"],
                    f"Source hash or path differs: {source_id}")
            with Image.open(source) as data:
                original = ImageOps.exif_transpose(data).convert("RGB")
            width, height = source_geometry(row, original.size)
            expected = (width, height)
            caption = override["caption"]
            prior = Path(refs[source_id]) if source_id in refs else (
                args.neutral_packets / f"{source_id}__s42__q8.vup" if args.neutral_packets else None)
            webp, _ = encode_webp(original, args.anchor_edge, args.anchor_quality)
            reference = None
            if prior is not None:
                prior_header, _, prior_meta = read_packet(prior)
                require(prior_header["caption"] == caption and
                        (prior_header["source_width"], prior_header["source_height"]) == original.size
                        and (prior_header["width"], prior_header["height"]) == expected, f"Historical neutral packet differs: {prior}")
                binary = frame(prior.read_bytes(), webp, args.sigma)
                path = args.out / "references" / f"{digest(binary)}.vaw"
                atomic_bytes(path, binary)
                _, _, _, reference = read_anchor_packet(path)
                require(reference["vup_sha256"] == prior_meta["sha256"], "Reference VUP was altered")
            params = {k: v for k, v in FIXED.items() if k != "size"}
            params.update(caption=caption, source_width=original.width, source_height=original.height,
                          width=width, height=height)
            with tempfile.TemporaryDirectory() as tmp:
                neutral = Path(tmp) / "neutral-capsule.vup"
                write_packet(neutral, np.zeros(FIXED["size"], dtype=np.float32), **params)
                binary = frame(neutral.read_bytes(), webp, args.sigma)
            identifier = digest(binary)
            packet = args.out / "packets" / f"{identifier}.vaw"
            atomic_bytes(packet, binary)
            header, vector, _, info = read_anchor_packet(packet)
            require(header["caption"] == caption and not np.any(vector) and info["packet_sha256"] == identifier,
                    "Initial native capsule failed its round trip")
            image = original.resize(expected, Image.Resampling.LANCZOS)
            for condition in conditions:
                teacher = f"targets/{source_id}-{condition}.png"
                save_png(args.out / teacher, build_target(image, condition))
                jobs.append({"packet_sha256": identifier, "target": teacher,
                             "target_sha256": file_sha256(args.out / teacher), "source_sha256": row["source_sha256"],
                             "source_id": source_id, "condition": condition, "partition": "native", "sigma": args.sigma})
            evidence.append({"source_id": source_id, "source_sha256": row["source_sha256"],
                             "initial_native_capsule": info, "reference_neutral_packet": reference})
        assert_same_json(args.out / "teacher-jobs.json", jobs)
        assert_same_json(args.out / "sender-preflight.json", {
            "sigma": args.sigma, "sources": selection, "conditions": list(conditions),
            "source_manifest_sha256": file_sha256(args.manifest),
            "caption_overrides_sha256": file_sha256(args.caption_overrides) if args.caption_overrides else None,
            "teacher_builder_sha256": file_sha256(Path(__file__).with_name("spatial_teachers.py")),
            "teacher_jobs_sha256": file_sha256(args.out / "teacher-jobs.json"),
            "source_packets": evidence})
    print(f"Prepared {len(selection)} authentic content anchors and {len(jobs)} sender-only fitting targets.", flush=True)


def fit_native(args):
    args.inputs = args.teachers = args.prepared
    manifest = args.prepared / "teacher-jobs.json"
    preflight = json.loads((args.prepared / "sender-preflight.json").read_bytes())
    require(file_sha256(manifest) == preflight["teacher_jobs_sha256"], "Prepared teacher manifest changed")
    sources = set(args.source or preflight["sources"])
    require(sources <= set(preflight["sources"]), "Unprepared source")
    args.partition, args.sigma = "native", preflight["sigma"]
    jobs = [row for row in json.loads(manifest.read_bytes()) if row["source_id"] in sources]
    require(len(jobs) == len(sources) * len(preflight["conditions"]), "Incomplete native pairs")
    run_fits(args, manifest, jobs)


def gpu_identity(args):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_TF="0")
    codec.load_upstream(args)
    identity, _ = codec.shared_identity("qwen-image", args.model, None, args.upstream, args.vaa / "vaa/onevector.py")
    require(identity == SHARED, "Shared Qwen/UniLoRA model identity differs")
    torch = codec.torch
    return {"shared_model": identity, "module_sha256": file_sha256(__file__), "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__), "cuda": torch.version.cuda}


def load_backend(args, captions, profile=(4, 4096, 0)):
    backend = AnchorQwen(args)
    embeddings = backend.embed(sorted(set(captions)))
    codec.torch.manual_seed(42)
    backend.inject(*profile)
    backend.model.to("cuda").eval()
    backend.vae.to("cuda")
    return backend, embeddings


def aligned_target_trajectory(backend, header, anchor_rgb, target_rgb, sigma, embedding):
    """Shift the frozen neutral path smoothly to the exact aligned teacher endpoint."""
    torch = codec.torch
    model = backend.model
    codec.onevector.enable(model, False)
    model.eval()
    with torch.no_grad():
        target = backend.encode_image(target_rgb)
        anchor, noise = backend.prepare_anchor(anchor_rgb, header["seed"])
        grid, base = backend.trajectory(anchor, noise, sigma, header, embedding)
        shift = target.float() - base[-1].float()
        steps = header["denoise_steps"]
        path = [latent.float() + (i / steps) * shift for i, latent in enumerate(base)]
        velocity = [(after - now) / (grid[i + 1] - grid[i]) for i, (now, after) in enumerate(zip(path, path[1:]))]
        base_error = [float((backend.predict(latent.to(backend.dtype), t.reshape(1).to(backend.dtype), embedding)
                             - desired).square().mean()) for latent, t, desired in zip(path, grid, velocity)]
        reference = backend.render(base[-1], header)
        vae_target = backend.render(target, header)
    backend.vae.to("cpu")
    codec.clear_memory()
    codec.onevector.enable(model, True)
    return grid, [value.to(backend.dtype) for value in path[:-1]], velocity, base_error, reference, vae_target


def fit_aligned(backend, header, anchor, target, meta, embedding, args):
    torch = codec.torch
    model = backend.model
    theta = model.unilora_theta_d["default"]
    grid, path, velocity, base_error, reference, vae_target = aligned_target_trajectory(
        backend, header, anchor, target, meta["sigma"] / 100, embedding)
    codec.onevector.set_strength(model, args.gain)
    model.train()
    if hasattr(model, "enable_gradient_checkpointing"):
        model.enable_gradient_checkpointing()
    optimizer = torch.optim.AdamW([theta], lr=args.lr, weight_decay=1e-4)
    losses = []
    order = np.random.default_rng(42)
    while len(losses) < args.updates:
        for index in order.permutation(len(path)):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=backend.dtype):
                output = backend.predict(path[index], grid[index].reshape(1).to(backend.dtype), embedding)
                loss = (output - velocity[index]).square().mean()
            require(torch.isfinite(loss).item(), "Nonfinite trajectory fit loss")
            loss.backward()
            require(theta.grad is not None and torch.isfinite(theta.grad).all().item(), "Missing or nonfinite adapter gradient")
            optimizer.step()
            losses.append(loss.item())
            if len(losses) in (1, args.updates) or len(losses) % 50 == 0:
                print("updates", len(losses), "recent loss", sum(losses[-20:]) / len(losses[-20:]), flush=True)
            if len(losses) == args.updates:
                break
    model.eval()
    vector = theta.detach().cpu().numpy().copy()
    del optimizer
    model.zero_grad(set_to_none=True)
    codec.clear_memory()
    return vector, {"base_velocity_mse_by_step": base_error, "training_losses": losses}, reference, vae_target


def fit_sender(args):
    teacher_file = args.teachers / "teacher-jobs.json"
    jobs = [r for r in json.loads(teacher_file.read_bytes()) if r["partition"] == args.partition
            and r["sigma"] == args.sigma and (not args.source or r["source_id"].endswith(args.source))]
    require(len(jobs) == (2 if args.source else 6), "Incomplete aligned sender pairs")
    jobs = sorted(jobs, key=lambda job: (job["source_id"], job["condition"] != "Pop_Art"))
    run_fits(args, teacher_file, jobs)


def run_fits(args, teacher_file, jobs):
    runtime = gpu_identity(args)
    with run_lock(args.out):
        assert_same_json(args.out / "fit-protocol.json", {**runtime, "partition": args.partition,
                         "sigma": args.sigma, "source_suffix": args.source, "lr": args.lr, "updates": args.updates,
                         "training_adapter_gain": args.gain,
                         "teacher_manifest_sha256": file_sha256(teacher_file), "teacher_rule": "aligned RGB endpoint over native neutral flow"})
        inputs = []
        for job in jobs:
            old = args.inputs / "packets" / f"{job['packet_sha256']}.vaw"
            header, _, anchor, info = read_anchor_packet(old)
            require(all(header[k] == v for k, v in FIXED.items()), "Fitting requires the new rank-4/4096 anchor capsule")
            target = args.teachers / job["target"]
            require(file_sha256(target) == job["target_sha256"] and info["packet_sha256"] == job["packet_sha256"],
                    f"Fit inputs differ: {job}")
            with Image.open(target) as image:
                require(image.format == "PNG" and image.size == anchor.size, f"Invalid aligned target: {target}")
                target_rgb = image.convert("RGB")
            inputs.append((job, old, header, anchor, info, target_rgb))
        backend, embeddings = load_backend(args, [header["caption"] for _, _, header, *_ in inputs])
        initial = codec.onevector.state(backend.model)
        receipts = []
        for job, old, header, anchor, info, target in inputs:
            label = f"{job['source_id']}-{job['condition']}"
            receipt_path = args.out / "fits" / f"{label}.json"
            if receipt_path.exists():
                receipt = json.loads(receipt_path.read_bytes())
                new = args.out / "packets" / f"{receipt['new']['packet_sha256']}.vaw"
                _, _, _, decoded = read_anchor_packet(new)
                require(receipt["initial"] == info and receipt["job"] == job and receipt["new"] == decoded,
                        f"Cached fit receipt differs: {receipt_path}")
            else:
                print("Fitting geometry-aligned target", label, flush=True)
                codec.onevector.load(backend.model, initial)
                backend.vae.to("cuda")
                embedding = [t.cuda() for t in embeddings[header["caption"]]]
                vector, stats, reference, vae_target = fit_aligned(backend, header, anchor, target, info, embedding, args)
                _, webp, sigma, _, _ = envelope_parts(old.read_bytes())
                with tempfile.TemporaryDirectory() as tmp:
                    inner = Path(tmp) / "adapter.vup"
                    fields = {k: v for k, v in header.items() if k not in ("size", "scale")}
                    write_packet(inner, vector, **fields)
                    payload = frame(inner.read_bytes(), webp, sigma, args.gain if args.gain != 1 else None)
                identifier = digest(payload)
                new = args.out / "packets" / f"{identifier}.vaw"
                atomic_bytes(new, payload)
                _, _, _, decoded = read_anchor_packet(new)
                require(decoded["webp_sha256"] == info["webp_sha256"] and identifier == decoded["packet_sha256"],
                        "Real anchored packet did not round trip")
                save_png(args.out / "fits" / f"{label}-base.png", reference)
                save_png(args.out / "fits" / f"{label}-vae-target.png", vae_target)
                receipt = {"job": job, "initial": info, "new": decoded, **stats}
                atomic_json(receipt_path, receipt)
                print("Fit packet saved", identifier, flush=True)
            receipts.append(receipt)
        atomic_json(args.out / "fit-index.json", receipts)


def decode_fitted(args):
    paths = sorted(args.packets.glob("*.vaw"))
    jobs = []
    for path in paths:
        header, vector, anchor, meta = read_anchor_packet(path)
        require(path.stem == meta["packet_sha256"], f"Bad fitted packet ID: {path}")
        jobs.append((False, header, vector, anchor, meta))
    require(bool(jobs), "No fitted packets")
    profiles = {(h["rank"], h["size"], h["projection_seed"]) for _, h, *_ in jobs}
    require(len(profiles) == 1, "Independent decoding batches must share an adapter projection")
    with run_lock(args.out):
        assert_same_json(args.out / "runtime.json", gpu_identity(args))
        assert_same_json(args.out / "packets.json", [meta for *_, meta in jobs])
        backend, embeddings = load_backend(args, [header["caption"] for _, header, *_ in jobs], next(iter(profiles)))

        def draw(anchor, header, vector, sigma, enabled, gain):
            embedding = [t.cuda() for t in embeddings[header["caption"]]]
            return backend.draw(anchor, header, vector, sigma, embedding, enabled, gain)

        write_index(args.out / "measurements.csv", read_results(args, jobs, draw))


def prepare_gain_grid(args):
    """Vary one shared numeric gain over the same fitted packets."""
    paths = sorted(args.packets.glob("*.vaw"))
    require(len(paths) >= 2, "Expected fitted pairs for the gain grid")
    index = []
    with run_lock(args.out):
        for path in paths:
            packet, webp, sigma, _, _ = envelope_parts(path.read_bytes())
            for gain in sorted(set(args.gain)):
                blob = frame(packet, webp, sigma, gain)
                dest = args.out / "packets" / f"{digest(blob)}.vaw"
                atomic_bytes(dest, blob)
                _, _, _, info = read_anchor_packet(dest)
                index.append({"initial_packet_sha256": path.stem, **info})
        assert_same_json(args.out / "gain-index.json", index)
    print(f"Prepared {len(index)} gain-grid packets, preserving the fitted Q8 VUP and original WebP.", flush=True)


def refine_endpoint(backend, header, anchor_rgb, teacher_rgb, initial, meta, embedding, args):
    """Train against the actual receiver endpoint through a short gradient window."""
    torch = codec.torch
    model = backend.model
    theta = model.unilora_theta_d["default"]
    codec.onevector.load(model, {"unilora_theta_d": torch.from_numpy(initial)})
    codec.onevector.enable(model, True)
    codec.onevector.set_strength(model, meta.get("adapter_gain", 1))
    initial_theta = theta.detach().clone()
    sigma = meta["sigma"] / 100
    tail_start = header["denoise_steps"] - args.tail
    require(tail_start > 0, "Tail window exceeds receiver steps")
    backend.vae.to("cuda")
    with torch.no_grad():
        target = backend.encode_image(teacher_rgb)
        anchor, noise = backend.prepare_anchor(anchor_rgb, header["seed"])
    backend.vae.to("cpu")
    codec.clear_memory()
    if hasattr(model, "enable_gradient_checkpointing"):
        model.enable_gradient_checkpointing()
    optimizer = torch.optim.AdamW([theta], lr=args.lr, weight_decay=0)
    prefix_mse, tail_losses, gradient_norms = [], [], []
    for update in range(args.updates):
        if update % args.refresh == 0:
            model.eval()
            with torch.no_grad():
                grid, states = backend.trajectory(anchor, noise, sigma, header, embedding)
                start = states[tail_start].detach()
                error = (states[-1].float() - target.float()).square().mean().item()
            prefix_mse.append({"update": update, "e2e_endpoint_mse": error})
            print("endpoint rollout", update, error, flush=True)
            model.train()
        optimizer.zero_grad(set_to_none=True)
        z = start
        with torch.autocast("cuda", dtype=backend.dtype):
            for now, after in zip(grid[tail_start:-1], grid[tail_start + 1:]):
                velocity = backend.predict(z, now.reshape(1).to(backend.dtype), embedding)
                z = (z.float() + (after - now) * velocity).to(backend.dtype)
            endpoint = (z.float() - target.float()).square().mean()
            penalty = args.regularization * (theta - initial_theta).square().mean()
            loss = endpoint + penalty
        require(torch.isfinite(loss).item(), "Nonfinite terminal endpoint loss")
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_([theta], args.clip, error_if_nonfinite=True)
        optimizer.step()
        tail_losses.append(endpoint.item())
        gradient_norms.append(gradient_norm.item())
    model.eval()
    with torch.no_grad():
        _, latest = backend.trajectory(anchor, noise, sigma, header, embedding)
        error = (latest[-1].float() - target.float()).square().mean().item()
    prefix_mse.append({"update": args.updates, "e2e_endpoint_mse": error})
    vector = theta.detach().cpu().numpy().copy()
    model.zero_grad(set_to_none=True)
    return vector, {"rollout_endpoint_history": prefix_mse, "tail_losses": tail_losses,
                    "preclip_gradient_norms": gradient_norms}


def refine_sender(args):
    runtime = gpu_identity(args)
    warm_index = args.warm_fit / "fit-index.json"
    examples = json.loads(warm_index.read_bytes())
    require(len(examples) in (2, 6) and {e["job"]["condition"] for e in examples} == {"Pop_Art", "No_Style"},
            "Expected warm-start pairs")
    with run_lock(args.out):
        assert_same_json(args.out / "fit-protocol.json", {**runtime, "warm_fit_index_sha256": file_sha256(warm_index),
                         "updates": args.updates, "tail": args.tail, "lr": args.lr, "rollout_refresh": args.refresh,
                         "regularization": args.regularization, "gradient_clip": args.clip,
                         "teacher_rule": "direct terminal latent loss with a truncated receiver-flow gradient"})
        records = []
        backend = None
        for example in examples:
            meta = example["new"]
            job = example["job"]
            label = f"{job['source_id']}-{job['condition']}"
            receipt_path = args.out / "fits" / f"{label}.json"
            warm = args.warm_fit / "packets" / f"{meta['packet_sha256']}.vaw"
            header, initial, anchor, unpacked = read_anchor_packet(warm)
            teacher = args.teachers / job["target"]
            require(unpacked == meta and file_sha256(teacher) == job["target_sha256"], f"Warm-start evidence differs: {label}")
            if receipt_path.exists():
                record = json.loads(receipt_path.read_bytes())
                _, _, _, actual = read_anchor_packet(args.out / "packets" / f"{record['new']['packet_sha256']}.vaw")
                require(record["initial"] == meta and record["job"] == job and record["new"] == actual,
                        f"Cached endpoint fit receipt differs: {label}")
            else:
                with Image.open(teacher) as image:
                    require(image.format == "PNG" and image.size == anchor.size, f"Bad aligned teacher: {teacher}")
                    target_rgb = image.convert("RGB")
                if backend is None:
                    captions = [read_anchor_packet(args.warm_fit / "packets" / f"{r['new']['packet_sha256']}.vaw")[0]["caption"]
                                for r in examples]
                    backend, embeddings = load_backend(args, captions)
                print("Refining anchored endpoint", label, flush=True)
                embedding = [t.cuda() for t in embeddings[header["caption"]]]
                vector, stats = refine_endpoint(backend, header, anchor, target_rgb, initial, meta, embedding, args)
                _, webp, sigma, gain, _ = envelope_parts(warm.read_bytes())
                with tempfile.TemporaryDirectory() as temp:
                    inner = Path(temp) / "adapter.vup"
                    fields = {k: v for k, v in header.items() if k not in ("size", "scale")}
                    write_packet(inner, vector, **fields)
                    payload = frame(inner.read_bytes(), webp, sigma, gain)
                packet_path = args.out / "packets" / f"{digest(payload)}.vaw"
                atomic_bytes(packet_path, payload)
                actual_header, _, _, new = read_anchor_packet(packet_path)
                require(new["webp_sha256"] == meta["webp_sha256"] and new["sigma"] == meta["sigma"]
                        and new.get("adapter_gain") == meta.get("adapter_gain")
                        and all(v == header[k] for k, v in actual_header.items() if k != "scale"),
                        "Refinement changed the receiver's non-vector inputs")
                for panel in ("base", "vae-target"):
                    rel = Path("fits") / f"{label}-{panel}.png"
                    atomic_bytes(args.out / rel, (args.warm_fit / rel).read_bytes())
                record = {"job": job, "initial": meta, "new": new, **stats}
                atomic_json(receipt_path, record)
            records.append(record)
        atomic_json(args.out / "fit-index.json", records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--history", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--mapping", type=Path, required=True)
    for action in ("receive", "verify", "freeze"):
        p = sub.add_parser(action)
        p.add_argument("--inputs", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--partition", choices=("development", "recheck"), default="development")
        p.add_argument("--lock", type=Path)
        if action == "receive":
            for key in ("model", "upstream", "vaa"):
                p.add_argument("--" + key, type=Path, required=True)
        if action == "freeze":
            p.add_argument("--sigma", type=int, choices=STRENGTHS, required=True)
            p.add_argument("--selection-evidence", type=Path, required=True)
    p = sub.add_parser("prepare-fit")
    for key in ("history", "mapping", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p = sub.add_parser("prepare-native")
    for key in ("manifest", "source-root", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--caption-overrides", type=Path)
    p.add_argument("--neutral-packets", type=Path)
    p.add_argument("--neutral-packet", action="append", default=[], metavar="SOURCE=PATH")
    p.add_argument("--source", action="append")
    p.add_argument("--style", action="append", required=True)
    p.add_argument("--sigma", type=int, choices=STRENGTHS, default=45)
    p.add_argument("--anchor-edge", type=int, default=ANCHOR_EDGE)
    p.add_argument("--anchor-quality", type=int, default=ANCHOR_QUALITY)
    p = sub.add_parser("prepare-gains")
    p.add_argument("--packets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gain", type=int, choices=GAINS, action="append", required=True)
    for action in ("fit", "fit-native", "decode-fitted", "refine"):
        p = sub.add_parser(action)
        for key in ("out", "model", "upstream", "vaa"):
            p.add_argument("--" + key, type=Path, required=True)
        if action == "decode-fitted":
            p.add_argument("--packets", type=Path, required=True)
        elif action == "refine":
            p.add_argument("--warm-fit", type=Path, required=True)
            p.add_argument("--teachers", type=Path, required=True)
            p.add_argument("--updates", type=int, default=64)
            p.add_argument("--tail", type=int, default=2)
            p.add_argument("--refresh", type=int, default=8)
            p.add_argument("--lr", type=float, default=.003)
            p.add_argument("--clip", type=float, default=1.)
            p.add_argument("--regularization", type=float, default=.02)
        elif action == "fit-native":
            p.add_argument("--prepared", type=Path, required=True)
            p.add_argument("--source", action="append")
            p.add_argument("--updates", type=int, default=200)
            p.add_argument("--lr", type=float, default=.015)
            p.add_argument("--gain", type=int, choices=GAINS, default=4)
        else:
            p.add_argument("--inputs", type=Path, required=True)
            p.add_argument("--teachers", type=Path, required=True)
            p.add_argument("--partition", choices=("development", "recheck"), default="development")
            p.add_argument("--source", choices=DEVELOPMENT + RECHECK)
            p.add_argument("--sigma", choices=STRENGTHS, type=int, required=True)
            p.add_argument("--updates", type=int, default=200)
            p.add_argument("--lr", type=float, default=.015)
            p.add_argument("--gain", type=int, choices=GAINS, default=1)
    args = parser.parse_args()
    if args.action == "prepare":
        make_inputs(args.history, args.inputs, args.mapping)
        return
    if args.action == "prepare-fit":
        prepare_fit(args)
        return
    if args.action == "prepare-native":
        args.source_root = args.source_root.resolve()
        require(16 <= args.anchor_edge <= 512 and 1 <= args.anchor_quality <= 100, "Invalid WebP anchor settings")
        prepare_native(args)
        return
    if args.action == "prepare-gains":
        prepare_gain_grid(args)
        return
    if args.action in ("fit", "fit-native", "decode-fitted", "refine"):
        args.model, args.upstream, args.vaa = args.model.resolve(), args.upstream.resolve(), args.vaa.resolve()
        if args.action in ("fit", "fit-native"):
            require(1 <= args.updates <= 5000 and 0 < args.lr <= .1, "Invalid training settings")
            if args.action == "fit":
                fit_sender(args)
            else:
                fit_native(args)
        elif args.action == "refine":
            require(1 <= args.updates <= 500 and 1 <= args.tail <= 4 and 1 <= args.refresh <= args.updates
                    and 0 < args.lr <= .02 and 0 < args.clip <= 10 and 0 <= args.regularization <= 10,
                    "Invalid endpoint refinement settings")
            refine_sender(args)
        else:
            decode_fitted(args)
        return
    if args.action == "freeze":
        require(args.partition == "development" and args.lock is not None, "Freeze development into --lock")
        lock, args.lock, sigma, args.sigma = args.lock, None, args.sigma, None
        verify(args, load_queue(args.inputs, "development", None))
        assert_same_json(lock, {"sigma": sigma, "queue_sha256": file_sha256(args.inputs / "queue.json"),
                                "development_measurements_sha256": file_sha256(args.out / "measurements.csv"),
                                "decision_sha256": file_sha256(args.selection_evidence)})
        return
    args.sigma = locked_sigma(args)
    jobs = load_queue(args.inputs, args.partition, args.sigma)
    if args.action == "receive":
        args.model, args.upstream, args.vaa = args.model.resolve(), args.upstream.resolve(), args.vaa.resolve()
        receive(args, jobs)
    else:
        verify(args, jobs)


if __name__ == "__main__":
    main()
