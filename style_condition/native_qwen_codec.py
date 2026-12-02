"""Send, inspect and decode standalone native Qwen/UniLoRA packets."""

import argparse
from decimal import Decimal, InvalidOperation, localcontext
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps

from . import anchor_qwen_trial as native, native_detail as detail, phase2_packet as vup
from .phase3_cloud import SHA256, atomic_bytes, atomic_json, encode_webp
from .shared_anchor_qwen_trial import rewrite_adapter


DEFAULT_BANK = (Path(__file__).resolve().parents[1]
                / "results/omni22/spatial-sender/qwen/joint-bank")
MAX_NATIVE_BYTES = 65536
MAX_DETAIL_BYTES = 16 * 1024 * 1024
MAX_WIRE_BYTES = MAX_NATIVE_BYTES + MAX_DETAIL_BYTES + detail.FIXED + 1024


def read_bank(bank):
    protocol = json.loads((bank / "fit-protocol.json").read_bytes())
    records = json.loads((bank / "fit-index.json").read_bytes())
    entries = {record["job"]["condition"]: record for record in records}
    native.require(protocol["shared_model"] == native.SHARED
                   and protocol["fitting"] == "source-balanced joint UniLoRA"
                   and (protocol["sigma"], protocol["gain"]) == (45, 4)
                   and len(set(protocol["source_ids"])) == 3
                   and len(entries) == len(records) == 23 and "No_Style" in entries
                   and entries.keys() == set(protocol["conditions"])
                   and all(r["source_ids"] == protocol["source_ids"] for r in records),
                   "Expected a complete three-source joint Qwen bank with 22 styles and No_Style")
    return entries


def read_wire(path):
    with path.open("rb") as stream:
        data = stream.read(MAX_WIRE_BYTES + 1)
    native.require(len(data) <= MAX_WIRE_BYTES, "Packet exceeds the size limit")
    return data


def unpack(data):
    detail_data = data[:4] == b"NDV1"
    neutral_high, output_size = None, None
    if detail_data:
        inner, neutral_high, output_size = detail.parts(data)
    else:
        inner = data
    native.require(inner[:4] == native.GAIN_MAGIC and len(inner) >= native.GAIN_PREFIX.size + 32,
                   "Expected a VAW2 packet or NDV1 containing VAW2")
    with TemporaryDirectory() as temporary:
        path = Path(temporary) / "inner.vaw"
        path.write_bytes(inner)
        header, vector, anchor, found = native.read_anchor_packet(path)
    native.require(all(header[field] == value for field, value in native.FIXED.items())
                   and (found["sigma"], found["adapter_gain"]) == (45, 4),
                   "Expected the joint Qwen rank-4/4096 Q8 profile, sigma 45 and gain 4")
    source_size = (header["source_width"], header["source_height"])
    native_size = (header["width"], header["height"])
    info = {**found, "wire_magic": "VAW2", "source_size": source_size,
            "output_size": native_size, "vector_q8_bytes": vector.size,
            "vup_header_checksum_bytes": found["vup_bytes"] - vector.size}
    if detail_data:
        _, _, _, _, detail_bytes, padding = detail.HEADER.unpack_from(data)
        native.require(output_size == source_size and max(output_size) <= 8192
                       and detail_bytes <= MAX_DETAIL_BYTES, "Invalid NDV1 detail dimensions or payload length")
        with Image.open(BytesIO(neutral_high), formats=["WEBP"]) as opened:
            native.require(opened.n_frames == 1 and all(n <= m for n, m in zip(opened.size, source_size)),
                           "Invalid NDV1 WebP geometry")
            opened.load()
        info.update(wire_magic="NDV1", output_size=output_size, packet_bytes=len(data),
                    bpp=8 * len(data) / found["source_pixels"], packet_sha256=native.digest(data),
                    native_packet_bytes=len(inner), native_packet_sha256=found["packet_sha256"],
                    detail_webp_bytes=detail_bytes, detail_envelope_bytes=detail.FIXED, detail_padding_bytes=padding)
    return header, vector, anchor, info


def ensure_distinct(*paths):
    resolved = [path.resolve() for path in paths if path is not None]
    native.require(len(resolved) == len(set(resolved)), "Input, output and receipt paths must be distinct")


def positive_bpp(value):
    try:
        rate = Decimal(value)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError("bpp must be a finite positive number") from exc
    if not rate.is_finite() or rate <= 0:
        raise argparse.ArgumentTypeError("bpp must be a finite positive number")
    return rate


def with_detail(packet, source, rate):
    from .spatial_adapter import SpatialAnchor

    native.require(max(source.size) <= 8192 and source.width * source.height <= 8388608,
                   "NDV1 is limited to 8192 pixels per side and 8,388,608 source pixels")
    pixels = source.width * source.height
    limit = min(rate, Decimal(MAX_WIRE_BYTES * 8))
    with localcontext() as context:
        context.prec = len(limit.as_tuple().digits) + len(str(pixels)) + 3
        max_bytes = min(int(limit * pixels * Decimal("0.125")), MAX_WIRE_BYTES)
    available = max_bytes - len(packet) - detail.FIXED
    native.require(available > 0, f"NDV1 budget is {max_bytes} bytes. VAW2 and NDV1 overhead need "
                   f"{len(packet) + detail.FIXED} bytes plus a detail WebP")
    webp = SpatialAnchor.encode(source, max_bytes=min(available, MAX_DETAIL_BYTES)).data
    native.require(len(webp) <= available, f"NDV1 budget is {max_bytes} bytes. The smallest result needs "
                   f"{len(packet) + detail.FIXED + len(webp)} bytes")
    return detail.wrap(packet, webp, source.size, 0), max_bytes


def send(args):
    ensure_distinct(args.image, args.packet, args.receipt)
    bank = args.bank.resolve()
    for output in (args.packet, args.receipt):
        if output is not None:
            native.require(not output.resolve().is_relative_to(bank), "Keep output files outside the style bank")
    styles = read_bank(bank)
    native.require(args.style in styles, f"Unknown style {args.style!r}. Run the styles command for available names")
    expected = styles[args.style]["new"]
    template_sha = expected["packet_sha256"]
    native.require(bool(SHA256.fullmatch(template_sha)), "Invalid style packet identity")
    template = read_wire(bank / "packets" / f"{template_sha}.vaw")
    _, template_vector, _, template_info = unpack(template)
    native.require(all(template_info[key] == value for key, value in expected.items()),
                   "Bank packet differs from its fitted record")
    template_vup, _, sigma, gain, _ = native.envelope_parts(template)

    source_data = args.image.read_bytes()
    with Image.open(BytesIO(source_data)) as image:
        native.require(getattr(image, "n_frames", 1) == 1, "Expected a single image")
        source = ImageOps.exif_transpose(image).convert("RGB")
    width, height = native.source_geometry({}, source.size)
    settings = {k: v for k, v in native.FIXED.items() if k != "size"}
    settings.update(caption=args.caption, source_width=source.width, source_height=source.height,
                    width=width, height=height)
    with TemporaryDirectory() as temporary:
        path = Path(temporary) / "source.vup"
        vup.write_packet(path, np.zeros(native.FIXED["size"], dtype=np.float32), **settings)
        rebound = rewrite_adapter(template_vup, path.read_bytes())
    webp, _ = encode_webp(source, native.ANCHOR_EDGE, native.ANCHOR_QUALITY)
    packet = native.frame(rebound, webp, sigma, gain)
    budget = {}
    if args.detail_bpp is not None:
        packet, max_bytes = with_detail(packet, source, args.detail_bpp)
        budget = {"requested_detail_bpp": str(args.detail_bpp), "max_packet_bytes": max_bytes}
    header, vector, _, info = unpack(packet)
    native.require(header["caption"] == args.caption and info["webp_sha256"] == native.digest(webp)
                   and np.array_equal(vector, template_vector), "Source or fitted vector changed during binding")
    info.update(budget, style=args.style, bank_packet_sha256=template_sha,
                source_sha256=native.digest(source_data))
    atomic_bytes(args.packet, packet)
    if args.receipt is not None:
        atomic_json(args.receipt, info)
    return info


def receive(args):
    ensure_distinct(args.packet, args.out)
    data = read_wire(args.packet)
    header, vector, anchor, info = unpack(data)
    for field in ("model", "upstream", "vaa"):
        setattr(args, field, getattr(args, field).resolve())
    runtime = native.gpu_identity(args)
    backend, embeddings = native.load_backend(args, [header["caption"]])
    embedding = [tensor.cuda() for tensor in embeddings[header["caption"]]]
    image = backend.draw(anchor, header, vector, info["sigma"] / 100, embedding, True, info["adapter_gain"])
    native.require(image.size == (header["width"], header["height"]), "Unexpected native reconstruction size")
    if info["wire_magic"] == "NDV1":
        image = detail.finish(data, image)
    stream = BytesIO()
    image.save(stream, format="PNG")
    png = stream.getvalue()
    atomic_bytes(args.out, png)
    return {**info, "png_sha256": native.digest(png), "rgb_sha256": native.digest(image.tobytes()),
            "runtime": runtime}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    styles = commands.add_parser("styles", help="List the names in the sender-side bank")
    sender = commands.add_parser("send", help="Bind a fitted Q8 vector to a new neutral image and caption")
    inspector = commands.add_parser("inspect", help="Validate a wire packet and show its byte counts")
    receiver = commands.add_parser("receive", help="Decode a wire packet on the shared Qwen environment")
    for command in (styles, sender):
        command.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    for command in (sender, inspector, receiver):
        command.add_argument("--packet", required=True, type=Path)
    sender.add_argument("--image", required=True, type=Path)
    sender.add_argument("--caption", required=True, help="Neutral description of the source image")
    sender.add_argument("--style", required=True, help="Name from the styles command")
    sender.add_argument("--detail-bpp", type=positive_bpp, help="Use NDV1 with this maximum total bpp")
    sender.add_argument("--receipt", type=Path, help="Optional sender-only JSON receipt")
    for option in ("out", "model", "upstream", "vaa"):
        receiver.add_argument(f"--{option}", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "styles":
            result = sorted(read_bank(args.bank))
        elif args.command == "send":
            result = send(args)
        elif args.command == "receive":
            result = receive(args)
        else:
            result = unpack(read_wire(args.packet))[-1]
    except (ValueError, OSError, RuntimeError, Image.DecompressionBombError) as exc:
        parser.exit(1, f"{args.command}: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
