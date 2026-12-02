"""Decode each Kodak24 UniLoRA packet with neutral and receiver-local style prompts."""

import argparse
from contextlib import nullcontext
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
import sys
from time import perf_counter

from PIL import Image

from . import phase2_codec as codec
from .phase2_packet import canonical_json, file_sha256, read_packet
from .phase3_cloud import assert_same_json, atomic_bytes, atomic_json, run_lock


NEUTRAL = "No_Style"
NEGATIVE_PROMPT = ""
CFG = 4.0
STYLE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
SOURCE_IDS = tuple(f"kodim{index:02d}" for index in range(1, 25))


def read_styles(path):
    registry = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(registry, dict):
        raise ValueError("Style registry must map style IDs to prompt strings")
    styles = {style: value for style, value in registry.items() if style != NEUTRAL}
    if len(styles) != 22 or len({style.casefold() for style in styles} | {NEUTRAL.casefold()}) != 23:
        raise ValueError("Expected 22 unique style IDs plus the reserved neutral condition")
    if any(not STYLE_ID.fullmatch(style) or not isinstance(value, str) or not value.strip()
           for style, value in styles.items()):
        raise ValueError("Each style needs a filename-safe ID and nonempty prompt text")
    return {style: styles[style].strip() for style in sorted(styles)}


def load_packets(directory):
    names = {source: f"{source}__s42__q8.vup" for source in SOURCE_IDS}
    actual = {path.name for path in directory.glob("*.vup") if path.is_file()}
    expected = set(names.values())
    if actual != expected:
        raise ValueError(f"Unexpected Kodak24 packet coverage; missing={sorted(expected - actual)}, "
                         f"extra={sorted(actual - expected)}")
    packets = {source: read_packet(directory / name) for source, name in names.items()}
    headers = [header for header, _, _ in packets.values()]
    for source, (header, _, _) in packets.items():
        if header["seed"] != 42 or header["bits"] != 8:
            raise ValueError(f"Packet seed or precision differs from its filename: {source}")
    settings = {(header["shared_model"], header["rank"], header["size"], header["projection_seed"])
                for header in headers}
    if len(settings) != 1:
        raise ValueError("Kodak24 packets must share the same model and UniLoRA projection")
    return packets, next(iter(settings))


def expected_records(source, header, packet, styles, protocol_sha256):
    caption = header["caption"]
    prompts = {NEUTRAL: caption, **{style: f"{description} {caption}" for style, description in styles.items()}}
    for style, prompt in prompts.items():
        yield {
            "status": "decoded", "source_id": source, "style_id": style, "prompt": prompt,
            "png": f"decoded/{source}__{style}.png", "packet": packet["file"],
            "packet_sha256": packet["sha256"], "packet_bytes": packet["bytes"],
            "source_pixels": packet["source_pixels"], "bpp": packet["bpp"],
            "width": header["width"], "height": header["height"], "seed": header["seed"],
            "denoise_steps": header["denoise_steps"], "cfg": CFG, "protocol_sha256": protocol_sha256,
        }


def record_path(out, expected):
    return out / "records" / f"{expected['source_id']}__{expected['style_id']}.json"


def verified(out, expected):
    try:
        record = json.loads(record_path(out, expected).read_text(encoding="utf-8"))
        if not isinstance(record, dict) or any(record.get(key) != value for key, value in expected.items()):
            return False
        elapsed = record.get("elapsed_seconds")
        if type(elapsed) not in (float, int) or not math.isfinite(elapsed) or elapsed < 0:
            return False
        png = out / expected["png"]
        if file_sha256(png) != record.get("png_sha256"):
            return False
        with Image.open(png) as image:
            if image.format != "PNG" or image.size != (expected["width"], expected["height"]):
                return False
            image.verify()
    except (OSError, ValueError, SyntaxError, OverflowError):
        return False
    return True


def configure_guidance(backend):
    model = backend.model
    adapters = tuple(codec.onevector.layers(model))

    class BaseModelView(codec.torch.nn.Module):
        """Share the model's parameters and bypass its adapter only for base predictions."""

        def __init__(self):
            super().__init__()
            self.model = model

        def cache_context(self, _label):
            return nullcontext()

        def forward(self, *args, **kwargs):
            previous = tuple(layer.disable_adapters for layer in adapters)
            try:
                for layer in adapters:
                    layer.disable_adapters = True
                return self.model(*args, **kwargs)
            finally:
                for layer, enabled in zip(adapters, previous):
                    layer.disable_adapters = enabled

    # The positive and base predictions share one set of weights. No cache spans their calls.
    if getattr(model, "is_cache_enabled", False):
        model.disable_cache()
    backend.pipe.transformer2 = BaseModelView()


def decode(backend, header, embedding, negative):
    prompt, mask = embedding
    negative_prompt, negative_mask = negative
    latent = backend.pipe(
        prompt_embeds=prompt.to("cuda"), prompt_embeds_mask=mask.to("cuda"),
        negative_prompt_embeds=negative_prompt.to("cuda"), negative_prompt_embeds_mask=negative_mask.to("cuda"),
        width=header["width"], height=header["height"], true_cfg_scale=CFG, output_type="latent",
        num_inference_steps=header["denoise_steps"],
        generator=codec.torch.Generator(device="cuda").manual_seed(header["seed"]),
    ).images
    pixels = backend.render(latent, header)
    if pixels.size != (header["width"], header["height"]):
        raise RuntimeError("Receiver rendered unexpected image dimensions")
    encoded = BytesIO()
    pixels.save(encoded, format="PNG")
    return encoded.getvalue()


def receive(args, packets, geometry, pending):
    codec.load_upstream(args)
    packet_identity, rank, size, projection_seed = geometry
    model_identity, _ = codec.shared_identity("qwen-image", args.model, None, args.upstream,
                                              args.vaa / "vaa" / "onevector.py")
    if model_identity != packet_identity:
        raise ValueError("The receiver's shared model identity differs from the packets")
    backend = codec.QwenBackend(args)
    embeddings = backend.embed(sorted({NEGATIVE_PROMPT, *(record["prompt"] for record in pending)}))
    backend.inject(rank, size, projection_seed)
    backend.model.eval().to("cuda")
    backend.vae.to("cuda")
    configure_guidance(backend)
    from unilora_utils import load_unilora_state_dict

    failures = 0
    current_source = None
    with codec.torch.no_grad():
        for expected in pending:
            source = expected["source_id"]
            header, vector, _ = packets[source]
            if source != current_source:
                load_unilora_state_dict(backend.model, {"unilora_theta_d": codec.torch.from_numpy(vector)})
                current_source = source
            for attempt in (1, 2):
                started = perf_counter()
                try:
                    png = decode(backend, header, embeddings[expected["prompt"]], embeddings[NEGATIVE_PROMPT])
                    record = dict(expected, png_sha256=sha256(png).hexdigest(),
                                  elapsed_seconds=perf_counter() - started)
                    atomic_bytes(args.out / expected["png"], png)
                    atomic_json(record_path(args.out, expected), record)
                except Exception as error:
                    print(f"{source} {expected['style_id']} attempt {attempt}: {type(error).__name__}: {error}",
                          file=sys.stderr, flush=True)
                    codec.clear_memory()
                    failures += attempt == 2
                else:
                    print(f"{source} {expected['style_id']} decoded", flush=True)
                    break
    return int(failures > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("packets", "styles", "model", "upstream", "vaa", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    for option in ("packets", "styles", "model", "upstream", "vaa", "out"):
        setattr(args, option, getattr(args, option).resolve())
    styles = read_styles(args.styles)
    packets, geometry = load_packets(args.packets)
    protocol = {
        "name": "Kodak24 UniLoRA receiver-side text conditioning",
        "receiver_sha256": file_sha256(Path(__file__)), "shared_model": geometry[0],
        "packet_sha256": {source: info["sha256"] for source, (_, _, info) in packets.items()},
        "cfg": CFG, "negative_prompt": NEGATIVE_PROMPT, "style_prompt_template": "{style} {caption}",
        "styles": styles,
    }
    protocol_sha256 = sha256(canonical_json(protocol)).hexdigest()
    with run_lock(args.out):
        assert_same_json(args.out / "protocol.json", {**protocol, "protocol_sha256": protocol_sha256})
        pending = [record for source, (header, _, info) in packets.items()
                   for record in expected_records(source, header, info, styles, protocol_sha256)
                   if not verified(args.out, record)]
        print(f"Verified {len(packets)} packets; {len(pending)}/{len(packets) * (len(styles) + 1)} images pending.",
              flush=True)
        return receive(args, packets, geometry, pending) if pending else 0


if __name__ == "__main__":
    raise SystemExit(main())
