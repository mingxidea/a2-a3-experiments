"""Render zero-content style-only controls through the frozen S0 sampler."""
import argparse
from dataclasses import asdict
import hashlib
import inspect
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

STYLES = ("3D_Chibi", "Ghibli", "LEGO", "Line", "Oil_Painting",
          "Origami", "Poly", "Pop_Art", "Rick_Morty", "Vector")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a7-receiver", type=Path, required=True)
    parser.add_argument("--a2", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sources", nargs="+")
    parser.add_argument("--styles", nargs="+", choices=STYLES, default=STYLES)
    args = parser.parse_args()
    sys.path[:0] = [str(args.a7_receiver.resolve()), str(args.a2.resolve())]
    import numpy as np
    import pilot
    import receiver
    import sampler
    import wire
    from style_condition.kodak24_receive import read_styles

    # Extend only the fixed seed in the frozen sampler. Refuse unexpected source.
    sample_source = inspect.getsource(sampler.sample)
    signature = "state, neutral, styled, negative):"
    seed_call = "manual_seed(42)"
    if sample_source.count(signature) != 1 or sample_source.count(seed_call) != 1:
        raise ValueError("Unexpected frozen sampler source")
    extended = sample_source.replace(signature, "state, neutral, styled, negative, seed):")
    extended = extended.replace(seed_call, "manual_seed(seed)")
    scope = {}
    exec(compile(extended, sampler.__file__, "exec"), scope)
    sample = scope["sample"]

    cloud = Path(os.getenv("VAA_CLOUD_ROOT", "/root/cloud-storage"))
    runtime = SimpleNamespace(
        model=Path(os.getenv("VAA_MODEL", cloud / "vaa-r5/models/Qwen-Image")),
        upstream=Path(os.getenv("VAA_UPSTREAM", cloud / "vaa-r5/src/upstream")),
        vaa=Path(os.getenv("VAA_RUNTIME", cloud / "omni22-cfg-trial-20261120/runtime")),
    )
    registry = args.a2 / "received"
    manifest = json.loads((registry / "manifest.json").read_bytes())
    dimensions = {r["id"]: (r["width"], r["height"]) for r in manifest["sources"]}
    sources = args.sources or list(wire.SOURCES)
    entries = {r["id"]: r for r in manifest["styles"]}
    descriptions = read_styles(registry / "style_prompts.json")
    styles = {style: receiver.read_adapter(registry / entries[style]["bank"],
                                           entries[style]["bank_sha256"]) for style in args.styles}
    paths = {}
    for style, (_, _, bank) in styles.items():
        request = wire.frame(3, bytes([wire.STYLES.index(style)]))
        for label, blob in (("installed", request),
                            ("first-use", wire.frame(2, bank.read_bytes()) + request)):
            path = args.out / "wire" / f"{style}.{label}.bin"
            pilot.atomic(path, blob)
            paths[style, label] = path

    native = receiver.native
    identity = native.gpu_identity(runtime)
    torch = native.codec.torch
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    schedule = sampler.SCHEMES["S0_baseline"]
    backend = native.AnchorQwen(runtime)
    records = []
    with torch.inference_mode():
        embed = backend.embed(sorted({"", *(descriptions[s] for s in styles)}))
        _, first_vector, _ = next(iter(styles.values()))
        zero_meta = dict(rank=1, size=32768, projection_seed=0)
        empty = {"zero": (zero_meta, np.zeros(32768, dtype=first_vector.dtype), None)}
        zero_factors = receiver.extract_factors(backend, empty)["zero"]
        zero_factors = {name: (a, torch.zeros_like(b)) for name, (a, b) in zero_factors.items()}
        style_factors = receiver.extract_factors(backend, styles)
        backend.vae.to("cuda")
        if getattr(backend.model, "is_cache_enabled", False):
            backend.model.disable_cache()
        for style, factors in style_factors.items():
            installed = paths[style, "installed"]
            first_use = paths[style, "first-use"]
            if installed.stat().st_size != 6:
                raise ValueError("Expected a 6-byte style request")
            with sampler.dynamic_layers(backend.model, zero_factors, factors) as state:
                for source in sources:
                    width, height = dimensions[source]
                    seed = 1000 + int(source.removeprefix("kodim"))
                    cfg = dict(width=width, height=height, seed=seed, denoise_steps=30,
                               sigma=1, cfg=4, native_cfg=True)
                    image = args.out / "images" / source / f"{style}.png"
                    receipt = image.with_suffix(".json")
                    record = dict(source=source, style=style, **cfg, schedule=asdict(schedule),
                                  runtime=identity, positive_prompt=descriptions[style],
                                  negative_prompt="", content_payload_bytes=0,
                                  content_profile=receiver.profile(zero_meta),
                                  installed_sha256=digest(installed), first_use_sha256=digest(first_use),
                                  sampler_sha256=digest(sampler.__file__), entry_sha256=digest(__file__))
                    old = json.loads(receipt.read_bytes()) if receipt.exists() else {}
                    canonical = json.loads(json.dumps(record))
                    if not (image.is_file() and all(old.get(k) == v for k, v in canonical.items())
                            and old.get("output_sha256") == digest(image)):
                        z, trace = sample(backend, width, height, schedule, state,
                                          embed[""], embed[descriptions[style]], embed[""], seed)
                        buffer = BytesIO()
                        backend.render(z, cfg).save(buffer, format="PNG")
                        pilot.atomic(image, buffer.getvalue())
                        pilot.atomic(receipt, json.dumps(dict(**record, **trace,
                                     output_sha256=digest(image)), indent=2).encode())
                    records.append(dict(id=f"indep-{source}-{style}", source=source, style=style,
                                        image=str(image.resolve()),
                                        reference=str((args.references / f"{source}.png").resolve()),
                                        installed_bpp=installed.stat().st_size * 8 / 393216,
                                        first_use_bpp=first_use.stat().st_size * 8 / 393216))
                    print(f"{len(records)}/{len(sources)*len(styles)} {image}", flush=True)
    pilot.atomic(args.out / "manifest.csv", pilot.csv_bytes(records))


if __name__ == "__main__":
    main()



