"""Compose independently projected Kodak content and bank style LoRAs in Qwen QKVO."""
import argparse
from contextlib import contextmanager
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import zipfile

from PIL import Image

HERE = Path(__file__).resolve().parent
CLOUD = Path(os.getenv("VAA_CLOUD_ROOT", "/root/cloud-storage"))
sys.path[:0] = [os.getenv("VAA_CODE_ROOT", str(
    CLOUD / "week-20261124/endpoint-round-a-24041aa3/code")), str(HERE.parents[1])]

from style_condition import anchor_qwen_trial as native, phase2_packet as packet


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_adapter(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Wrong packet checksum: {path}")
    meta, vector, _ = packet.read_packet(path)
    if meta["shared_model"] != native.SHARED:
        raise ValueError(f"Wrong model identity: {path}")
    return meta, vector, path


def profile(meta):
    return tuple(meta[key] for key in ("rank", "size", "projection_seed"))


def load_inputs(args):
    manifest = json.loads((args.input / "manifest.json").read_bytes())
    sources = {row["id"]: row for row in manifest["sources"]}
    styles = {row["id"]: row for row in manifest["styles"]}
    content, bank = {}, {}
    for key in args.sources or sources:
        row = sources[key]
        path = args.input / "content" / f"{key}.vup"
        record = json.loads(path.with_suffix(".json").read_bytes())
        adapter = read_adapter(path, record["packet_sha256"])
        if (adapter[0]["caption"] != row["caption"]
                or (adapter[0]["source_width"], adapter[0]["source_height"]) != (row["width"], row["height"])
                or record["source_id"] != key or record["style_id"] != "No_Style"):
            raise ValueError(f"Content packet does not match {key}")
        content[key] = (row, adapter)
    for key in args.styles or styles:
        row = styles[key]
        bank[key] = read_adapter(args.input / row["bank"], row["bank_sha256"])
    return content, bank


def extract_factors(backend, adapters):
    """Project each packet using its own rank, index map and count normalization."""
    codec = native.codec
    profiles = {profile(meta) for meta, _, _ in adapters.values()}
    if len(profiles) != 1:
        raise ValueError("Incompatible packet profiles within adapter bank")
    codec.torch.manual_seed(42)
    names = tuple(backend.inject(*profiles.pop()))
    model = backend.model
    model.to("cuda").eval()
    model.requires_grad_(False)
    output = {}
    for key, (_, vector, _) in adapters.items():
        codec.onevector.load(model, {"unilora_theta_d": codec.torch.from_numpy(vector)})
        output[key] = {
            name: tuple(value.detach().to("cpu", copy=True) for value in
                        model.get_submodule(name)._get_lora_matrices("default"))
            for name in names
        }
    for name in names:
        parent, child = name.rsplit(".", 1)
        layer = model.get_submodule(name)
        setattr(model.get_submodule(parent), child, layer.get_base_layer())
    del model.unilora_theta_d
    codec.clear_memory()
    return output


@contextmanager
def merged_layers(model, branches):
    """Concatenate low-rank factors so the forward residual equals the sum of B A."""
    torch = native.codec.torch
    linear = torch.nn.functional.linear
    handles = []

    def hook_for(a, b):
        def add(_module, inputs, output):
            if getattr(model, "_route4_base_view", False):
                return output
            residual = linear(linear(inputs[0].to(a.dtype), a), b)
            return (output + residual).to(output.dtype)
        return add

    try:
        active = [(factors, gain) for factors, gain in branches if gain != 0]
        if active:
            names = active[0][0].keys()
            if any(factors.keys() != names for factors, _ in active):
                raise ValueError("Adapter QKVO layer sets differ")
            for name in names:
                parts = [(factors[name], gain) for factors, gain in active]
                layer = model.get_submodule(name)
                device = layer.weight.device
                a = torch.cat([pair[0] for pair, _ in parts], dim=0).to(device)
                b = torch.cat([pair[1] * gain for pair, gain in parts], dim=1).to(device)
                handles.append(layer.register_forward_hook(hook_for(a, b)))
        yield
    finally:
        for handle in handles:
            handle.remove()


def configure_native_cfg(backend):
    """Match Kodak24's positive adapted / negative shared-base guidance."""
    from contextlib import nullcontext

    model = backend.model

    class SharedBase(native.codec.torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def cache_context(self, _label):
            return nullcontext()

        def forward(self, *args, **kwargs):
            previous = getattr(model, "_route4_base_view", False)
            model._route4_base_view = True
            try:
                return model(*args, **kwargs)
            finally:
                model._route4_base_view = previous

    if getattr(model, "is_cache_enabled", False):
        model.disable_cache()
    backend.pipe.transformer2 = SharedBase()


def render(backend, cfg, initial, positive, negative):
    torch = native.codec.torch
    if cfg.get("native_cfg"):
        prompt, mask = positive
        negative_prompt, negative_mask = negative
        latent = backend.pipe(
            prompt_embeds=prompt, prompt_embeds_mask=mask,
            negative_prompt_embeds=negative_prompt, negative_prompt_embeds_mask=negative_mask,
            width=cfg["width"], height=cfg["height"], true_cfg_scale=cfg["cfg"], output_type="latent",
            num_inference_steps=cfg["denoise_steps"],
            generator=torch.Generator(device="cuda").manual_seed(cfg["seed"]),
        ).images
    elif initial is None and cfg["cfg"] == 1:
        latent = backend.denoise(positive, cfg)
    else:
        latent, noise = initial
        grid = backend.flow_grid(cfg["sigma"], cfg["denoise_steps"], latent)
        latent = torch.lerp(latent.float(), noise.float(), grid[0]).to(backend.dtype)
        for now, after in zip(grid[:-1], grid[1:]):
            t = now.reshape(1).to(backend.dtype)
            cond = backend.predict(latent, t, positive)
            velocity = cond
            if cfg["cfg"] != 1:
                uncond = backend.predict(latent, t, negative)
                velocity = uncond + cfg["cfg"] * (cond - uncond)
                velocity *= cond.norm(dim=-1, keepdim=True) / velocity.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            latent = (latent.float() + (after - now) * velocity).to(backend.dtype)
    if not torch.isfinite(latent).all().item():
        raise RuntimeError("Nonfinite composed latent")
    return backend.render(latent, cfg)


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_bytes(data)
    temporary.replace(path)


def bundle(path, record, content, style, anchor):
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("generation.json", json.dumps(record, indent=2))
        archive.write(content, "content.vup")
        archive.write(style, "style.vup")
        if anchor:
            archive.write(anchor, "source.png")
    write_atomic(path, buffer.getvalue())


def replay(args):
    with TemporaryDirectory() as temporary, zipfile.ZipFile(args.replay) as archive:
        inputs = Path(temporary)
        record = json.loads(archive.read("generation.json"))
        key, style = record["source_id"], record["style_id"]
        if not all(item and Path(item).name == item and item not in {".", ".."} for item in (key, style)):
            raise ValueError("Invalid source or style identifier in replay bundle")
        content_path = inputs / "content.vup"
        style_path = inputs / "style.vup"
        content_path.write_bytes(archive.read("content.vup"))
        style_path.write_bytes(archive.read("style.vup"))
        adapter = read_adapter(content_path, record["content_sha256"])
        style_adapter = read_adapter(style_path, record["style_sha256"])
        source = {"caption": record["caption"]}
        if record["anchor_sha256"]:
            source.update(path="source.png", sha256=record["anchor_sha256"])
            (inputs / source["path"]).write_bytes(archive.read(source["path"]))
        args.input = inputs
        for name in ("width", "height", "seed", "sigma", "cfg", "content_gain", "style_gain"):
            setattr(args, name, record[name])
        args.steps = record["denoise_steps"]
        args.controls = "none"
        args.native_cfg = record.get("native_cfg", False)
        run(args, {key: (source, adapter)}, {style: style_adapter}, replay_record=record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "input")
    parser.add_argument("--out", type=Path, default=HERE / "out/route4")
    parser.add_argument("--sources", nargs="+")
    parser.add_argument("--styles", nargs="+")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--width", type=int, default=576)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--sigma", type=float, default=1)
    parser.add_argument("--cfg", type=float, default=1)
    parser.add_argument("--native-cfg", action="store_true", help="Use the Kodak24 shared-base CFG receiver from pure noise")
    parser.add_argument("--content-gain", type=float, default=1)
    parser.add_argument("--style-gain", type=float, default=4)
    parser.add_argument("--controls", choices=("first", "all", "content", "none"), default="first")
    parser.add_argument("--style-text", action="store_true", help="Use the existing Kodak24 style descriptions")
    parser.add_argument("--resume", action="store_true", help="Keep verified jobs with matching settings")
    parser.add_argument("--pilot", action="store_true", help="Compare fixed-noise and source-anchored samples")
    parser.add_argument("--pilot-sigma", nargs="+", type=float, default=(1., .62))
    parser.add_argument("--pilot-gains", nargs="+", type=float, help="Sweep these style LoRA gains")
    parser.add_argument("--replay", type=Path, help="Regenerate one output from its replay ZIP")
    parser.add_argument("--validate", action="store_true", help="Check packet inputs without loading Qwen")
    args = parser.parse_args()
    if (min(args.width, args.height, args.steps) <= 0 or args.width % 16 or args.height % 16
            or not all(0 < sigma <= 1 for sigma in [args.sigma, *args.pilot_sigma])
            or not all(math.isfinite(v) and v > 0
                                                 for v in (args.cfg, args.content_gain, args.style_gain, *(args.pilot_gains or ())))):
        parser.error("Use positive steps and gains, 16-pixel aligned dimensions and sigma in (0, 1].")
    if args.native_cfg and (args.sigma != 1 or args.cfg <= 1
                            or (args.pilot and any(sigma != 1 for sigma in args.pilot_sigma))):
        parser.error("--native-cfg requires pure noise and --cfg above 1.")
    if args.replay:
        replay(args)
        return
    if args.pilot:
        args.sources = ["kodim03", "kodim13", "kodim23"]
        args.styles = ["Pop_Art", "Chinese_Ink", "Pixel"]
    content, bank = load_inputs(args)
    if args.validate:
        for name, adapters in (("content", [item[1] for item in content.values()]), ("style", bank.values())):
            print(name, len(adapters), sorted({profile(meta) for meta, _, _ in adapters}))
        return
    run(args, content, bank)


def run(args, content, bank, replay_record=None):
    runtime = SimpleNamespace(
        model=Path(os.getenv("VAA_MODEL", str(CLOUD / "vaa-r5/models/Qwen-Image"))),
        upstream=Path(os.getenv("VAA_UPSTREAM", str(CLOUD / "vaa-r5/src/upstream"))),
        vaa=Path(os.getenv("VAA_RUNTIME", str(CLOUD / "omni22-cfg-trial-20261120/runtime"))))
    runtime_id = native.gpu_identity(runtime)
    torch = native.codec.torch
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    backend = native.AnchorQwen(runtime)
    descriptions = {}
    if args.style_text and not replay_record:
        from style_condition.kodak24_receive import read_styles

        descriptions = read_styles(args.input / "style_prompts.json")
    prompts = {}
    for index, (source, (row, _)) in enumerate(content.items()):
        for style_index, style in enumerate(bank):
            if args.pilot and index != style_index:
                continue
            caption = row["caption"]
            prompts[source, style] = replay_record.get("positive_prompt", caption) if replay_record else (
                f"{descriptions[style]} {caption}" if style in descriptions else caption)
    embed = backend.embed(sorted({*prompts.values(), ""}))
    with torch.inference_mode():
        content_factors = extract_factors(backend, {key: adapter for key, (_, adapter) in content.items()})
        style_factors = extract_factors(backend, bank)
        backend.vae.to("cuda")
        if args.native_cfg:
            configure_native_cfg(backend)
        settings = [(sigma, "noise" if sigma == 1 else f"source-{round(sigma * 100):03d}")
                    for sigma in args.pilot_sigma] if args.pilot else [(args.sigma, None)]
        root = args.out
        gains = args.pilot_gains if args.pilot and args.pilot_gains else (args.style_gain,)
        for sigma, label in settings:
            args.sigma = sigma
            for gain in gains:
                args.style_gain = gain
                args.out = root / "pilot" / label if label else root
                if args.pilot and args.pilot_gains:
                    args.out /= f"style-gain-{gain:g}"
                generate(args, content, bank, content_factors, style_factors, backend, embed, prompts,
                         runtime_id, replay_record)


def generate(args, content, bank, content_factors, style_factors, backend, embed, prompts, runtime_id, replay_record):
    negative = tuple(value.cuda() for value in embed[""])
    for source_index, (source, (row, (content_meta, _, content_path))) in enumerate(content.items()):
        anchor_path = None
        initial = None
        if not args.native_cfg and (args.sigma < 1 or args.cfg != 1):
            # The shape of the pure-noise CFG path requires no source pixel access.
            rgb = Image.new("RGB", (args.width, args.height))
            if args.sigma < 1:
                anchor_path = args.input / row["path"]
                if digest(anchor_path) != row["sha256"]:
                    raise ValueError(f"Wrong source checksum: {source}")
                with Image.open(anchor_path) as original:
                    rgb = original.convert("RGB").resize(rgb.size, Image.Resampling.LANCZOS)
            initial = backend.prepare_anchor(rgb, args.seed)
        for index, (style, (style_meta, _, style_path)) in enumerate(bank.items()):
            if args.pilot and source_index != index:
                continue
            prompt = prompts[source, style]
            positive = tuple(value.cuda() for value in embed[prompt])
            modes = {"both": (args.content_gain, args.style_gain)}
            if args.controls == "content":
                modes["content_only"] = (args.content_gain, 0)
            if args.controls == "all" or (args.controls == "first" and index == 0):
                modes.update(off=(0, 0), content_only=(args.content_gain, 0), style_only=(0, args.style_gain))
            if replay_record:
                modes = {replay_record["arm"]: (args.content_gain, args.style_gain)}
            for arm, (cg, sg) in modes.items():
                path = (args.out / source / f"{style}.png" if arm == "both" else
                        args.out / "controls" / source / style / f"{arm}.png")
                config = dict(width=args.width, height=args.height, seed=args.seed,
                              denoise_steps=args.steps, sigma=args.sigma, cfg=args.cfg, native_cfg=args.native_cfg)
                record = dict(**config, source_id=source, style_id=style, arm=arm,
                              caption=row["caption"], positive_prompt=prompt, negative_prompt="", runtime=runtime_id,
                              content_gain=cg, style_gain=sg, content_profile=profile(content_meta),
                              style_profile=profile(style_meta), layers=len(content_factors[source]),
                              content_sha256=digest(content_path), style_sha256=digest(style_path),
                              anchor_sha256=digest(anchor_path) if anchor_path else None,
                              sampler=("Kodak24 Qwen shared-base CFG scheduler" if args.native_cfg else
                                       "linear flow Euler" if initial else "Qwen pipeline scheduler"),
                              merge="per layer: base + g_content B_content A_content + g_style B_style A_style",
                              code_sha256=digest(Path(__file__)))
                receipt_path = path.with_suffix(".json")
                bundle_path = path.with_suffix(".zip")
                if args.resume and path.is_file() and receipt_path.is_file() and bundle_path.is_file():
                    existing = json.loads(receipt_path.read_bytes())
                    with zipfile.ZipFile(bundle_path) as saved:
                        saved_record = json.loads(saved.read("generation.json"))
                        valid_bundle = saved_record == existing and saved.testzip() is None
                    if (valid_bundle and all(existing.get(key) == value for key, value in
                            json.loads(json.dumps(record)).items())
                            and digest(path) == existing["output_sha256"]):
                        print(source, style, arm, "verified existing", flush=True)
                        continue
                with merged_layers(backend.model, ((content_factors[source], cg), (style_factors[style], sg))):
                    image = render(backend, config, initial, positive, negative)
                stream = BytesIO()
                image.save(stream, format="PNG")
                write_atomic(path, stream.getvalue())
                record.update(output_sha256=digest(path), output_size=list(image.size))
                if replay_record:
                    record["replay_png_matches"] = record["output_sha256"] == replay_record["output_sha256"]
                bundle(bundle_path, record, content_path, style_path, anchor_path)
                write_atomic(receipt_path, json.dumps(record, indent=2).encode())
                print(source, style, arm, record["output_sha256"][:12], flush=True)


if __name__ == "__main__":
    main()
