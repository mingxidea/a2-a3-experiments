"""Bind Kodak anchors to a frozen style bank and decode the resulting VAW2 packets."""

import argparse
from io import BytesIO
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image

from style_condition import native_qwen_codec as codec
from style_condition.phase3_cloud import atomic_bytes, atomic_json, encode_webp

native = codec.native
SWEEP = ((32, 2), (45, 2), (45, 4), (60, 4))


def bind(source, bank, caption, sigma=45, gain=4):
    width, height = native.source_geometry({}, source.size)
    settings = {key: value for key, value in native.FIXED.items() if key != "size"}
    settings.update(caption=caption, source_width=source.width, source_height=source.height,
                    width=width, height=height)
    with TemporaryDirectory() as temporary:
        path = Path(temporary) / "source.vup"
        codec.vup.write_packet(path, np.zeros(native.FIXED["size"], dtype=np.float32), **settings)
        anchor_header = path.read_bytes()
    webp, _ = encode_webp(source, native.ANCHOR_EDGE, native.ANCHOR_QUALITY)
    return native.frame(codec.rewrite_adapter(bank, anchor_header), webp, sigma, gain)


def verified(data, expected):
    native.require(native.digest(data) == expected, "Input fingerprint differs from the manifest")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", action="append")
    parser.add_argument("--style", action="append")
    parser.add_argument("--pack-only", action="store_true")
    parser.add_argument("--sweep", action="store_true",
                        help="Scan four sigma/gain settings under out/sweep")
    for key in ("model", "upstream", "vaa"):
        parser.add_argument("--" + key, type=Path)
    args = parser.parse_args()
    if not args.pack_only and not all((args.model, args.upstream, args.vaa)):
        parser.error("Decoding requires --model, --upstream and --vaa")
    manifest = json.loads((args.input / "manifest.json").read_bytes())
    sources = {row["id"]: row for row in manifest["sources"]}
    styles = {row["id"]: row for row in manifest["styles"]}
    source_ids = args.source or (["kodim13"] if args.sweep else list(sources))
    style_ids = args.style or (["Line", "Origami", "Pixel"] if args.sweep else list(styles))
    profiles = SWEEP if args.sweep else ((45, 4),)
    if set(source_ids) - sources.keys() or set(style_ids) - styles.keys():
        parser.error("Unknown source or style ID")
    banks = {key: verified((args.input / styles[key]["bank"]).read_bytes(),
                           styles[key]["bank_sha256"]) for key in style_ids}

    if not args.pack_only:
        for key in ("model", "upstream", "vaa"):
            setattr(args, key, getattr(args, key).resolve())
        runtime = native.gpu_identity(args)
        backend, embeddings = native.load_backend(args, [sources[key]["caption"] for key in source_ids])

    for stem in source_ids:
        row = sources[stem]
        original = verified((args.input / row["path"]).read_bytes(), row["sha256"])
        with Image.open(BytesIO(original)) as opened:
            source = opened.convert("RGB")
        for style, (sigma, gain) in product(style_ids, profiles):
            started = perf_counter()
            packet = bind(source, banks[style], row["caption"], sigma, gain)
            profile = f"sigma{sigma}-gain{gain}"
            dest = (args.out / "sweep" / stem / style / profile if args.sweep
                    else args.out / stem / style)
            packet_path = dest.with_suffix(".vaw")
            atomic_bytes(packet_path, packet)
            if args.sweep:
                header, vector, anchor, info = native.read_anchor_packet(packet_path)
                native.require(all(header[key] == value for key, value in native.FIXED.items())
                               and (info["sigma"], info["adapter_gain"]) == (sigma, gain),
                               "Unexpected sweep VAW2 profile")
                info.update(wire_magic="VAW2", source_size=(header["source_width"], header["source_height"]),
                            output_size=(header["width"], header["height"]), vector_q8_bytes=vector.size)
            else:
                header, vector, anchor, info = codec.unpack(packet)
            if args.pack_only:
                print(f"{stem}/{style} {profile} packed {info['packet_sha256']}", flush=True)
                continue
            caption = header["caption"]
            embedding = [tensor.cuda() for tensor in embeddings[caption]]
            image = backend.draw(anchor, header, vector, info["sigma"] / 100,
                                 embedding, True, info["adapter_gain"])
            native.require(image.size == (header["width"], header["height"]), "Wrong decode dimensions")
            stream = BytesIO()
            image.save(stream, format="PNG")
            png = stream.getvalue()
            atomic_bytes(dest.with_suffix(".png"), png)
            receipt = {**info, "source": stem, "style": style, "source_sha256": row["sha256"],
                       "bank_sha256": styles[style]["bank_sha256"], "runtime": runtime,
                       "png_sha256": native.digest(png), "rgb_sha256": native.digest(image.tobytes()),
                       "elapsed_seconds": perf_counter() - started}
            atomic_json(dest.with_suffix(".json"), receipt)
            print(f"{stem}/{style} {profile} decoded {receipt['png_sha256']}", flush=True)


if __name__ == "__main__":
    main()
