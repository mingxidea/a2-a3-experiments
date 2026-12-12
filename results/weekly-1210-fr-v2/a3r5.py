"""Build and independently inspect installed A3R5 hybrid streams."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import struct
import zlib

from PIL import Image


HEADER = struct.Struct(">4sHHI")
REQUEST = struct.Struct(">BIB")
STYLES = "3D_Chibi American_Cartoon Chinese_Ink Clay_Toy Fabric Ghibli Irasutoya Jojo LEGO Line Macaron Oil_Painting Origami Paper_Cutting Picasso Pixel Poly Pop_Art Rick_Morty Snoopy Van_Gogh Vector".split()
PILOT_STYLES = ("Oil_Painting", "Vector", "Origami", "Rick_Morty")
RATES = {
    "R015": ("R005", 737, 96),
    "R055": ("R020", 2703, 160),
    "R120": ("R055", 5898, 256),
    "R220": ("R120", 10813, 320),
}


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def encode_webp(image, budget, long_edge):
    # Prefer the prescribed spatial size, then the highest quality that fits.
    for edge in range(long_edge, 31, -8):
        thumb = image.copy()
        thumb.thumbnail((edge, edge), Image.Resampling.LANCZOS)
        for quality in range(95, 4, -5):
            out = BytesIO()
            thumb.save(out, "WEBP", quality=quality, method=6)
            webp = out.getvalue()
            if len(webp) <= budget:
                return webp, quality
    raise ValueError(f"No valid WebP fits {budget} bytes")


def pack(content, webp, style):
    return (
        HEADER.pack(b"A3R5", len(content), len(webp), zlib.crc32(content + webp))
        + content + webp + REQUEST.pack(3, 1, STYLES.index(style))
    )


def read(path, codec):
    blob = path.read_bytes()
    if len(blob) < HEADER.size + REQUEST.size:
        raise ValueError("Truncated A3R5 frame")
    magic, content_size, webp_size, checksum = HEADER.unpack_from(blob)
    body = blob[HEADER.size:-REQUEST.size]
    kind, size, style_index = REQUEST.unpack_from(blob, len(blob) - REQUEST.size)
    if (magic != b"A3R5" or min(content_size, webp_size) == 0 or
            len(body) != content_size + webp_size or zlib.crc32(body) != checksum or
            kind != 3 or size != 1 or style_index >= len(STYLES)):
        raise ValueError("Invalid A3R5 framing, CRC or style request")
    content, webp = body[:content_size], body[content_size:]
    if content[:4] != b"A3R4":
        raise ValueError("Expected A3R4 content")
    meta, vector = codec.decode(content)
    geometry = (meta["source_width"], meta["source_height"])
    if sorted(geometry) != [512, 768]:
        raise ValueError("Expected Kodak geometry")
    with Image.open(BytesIO(webp), formats=["WEBP"]) as image:
        if image.size[0] > 320 or image.size[1] > 320 or getattr(image, "n_frames", 1) != 1:
            raise ValueError("Invalid spatial anchor dimensions or frame count")
        thumb = image.convert("RGB")
    rate = path.parent.name.split("-")[-1]
    if rate in RATES and len(blob) > RATES[rate][1]:
        raise ValueError("Installed stream exceeds the target rate")
    info = dict(
        style=STYLES[style_index], installed_bytes=len(blob), installed_bpp=len(blob) * 8 / 393216,
        frame_overhead_bytes=HEADER.size, style_request_bytes=REQUEST.size,
        content_bytes=content_size, webp_bytes=webp_size, width=geometry[0], height=geometry[1],
        thumbnail_width=thumb.width, thumbnail_height=thumb.height, stream_sha256=sha(blob),
        content_frame_sha256=sha(content), webp_sha256=sha(webp),
        thumbnail_rgb_sha256=sha(thumb.tobytes()), theta_sha256=sha(vector.astype("<f4").tobytes()),
    )
    return meta, vector, thumb.resize(geometry, Image.Resampling.BICUBIC), info


def build(kodak, fit, out, codec, tags):
    rows = []
    for source in ("kodim03", "kodim13", "kodim23"):
        with Image.open(kodak / f"{source}.png") as original:
            image = original.convert("RGB")
        for tag in tags:
            inner_tag, cap, long_edge = RATES[tag]
            content_path = fit / f"{source}-{inner_tag}" / "content.bin"
            content = content_path.read_bytes()
            meta, vector = codec.decode(content)
            expected_vector = sha(vector.astype("<f4").tobytes())
            reference = content_path.with_name("reference.npy")
            if reference.exists():
                import numpy as np

                if not np.array_equal(np.load(reference, allow_pickle=False), vector):
                    raise ValueError(f"Archived sender vector differs: {content_path}")
            if image.size != (meta["source_width"], meta["source_height"]):
                raise ValueError(f"Source geometry mismatch: {content_path}")
            webp, quality = encode_webp(image, cap - HEADER.size - REQUEST.size - len(content), long_edge)
            for style in PILOT_STYLES:
                path = out / f"{source}-{tag}" / f"{style}.installed.bin"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(pack(content, webp, style))
                _, _, _, info = read(path, codec)
                if (info["theta_sha256"] != expected_vector or info["content_frame_sha256"] != sha(content)
                        or info["webp_sha256"] != sha(webp) or info["style"] != style):
                    raise ValueError(f"Stream did not round-trip: {path}")
                rows.append(dict(source=source, tag=tag, inner_tag=inner_tag, byte_cap=cap,
                                 webp_quality=quality, sender_reference_checked=reference.exists(),
                                 stream=path.relative_to(out).as_posix(), **info))
    print(json.dumps(rows, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    make = sub.add_parser("build")
    make.add_argument("kodak", type=Path)
    make.add_argument("fit", type=Path)
    make.add_argument("out", type=Path)
    make.add_argument("--rates", nargs="+", choices=RATES, default=tuple(RATES))
    verify = sub.add_parser("inspect")
    verify.add_argument("packet", type=Path)
    args = parser.parse_args()
    from types import SimpleNamespace
    from codec_a3r4_compact import read as read_content

    def decode(content):
        result = read_content(content)
        return result.meta, result.vector

    codec = SimpleNamespace(decode=decode)

    if args.mode == "build":
        build(args.kodak, args.fit, args.out, codec, args.rates)
    else:
        print(json.dumps(read(args.packet, codec)[3], indent=2))


if __name__ == "__main__":
    main()



