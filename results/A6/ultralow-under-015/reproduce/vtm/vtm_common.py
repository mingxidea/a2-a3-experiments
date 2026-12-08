"""Shared mechanics for the A6 VTM ultra-low-rate points.

Mechanics are copied verbatim from
results/A2-codec-demo/baselines-resampled/vtm_resampled.py (read-only reference):
  * Pillow BICUBIC resampling from the RGB original
  * ffmpeg rgb24 -> yuv444p with the frozen BT.709 filters, over pipes
  * EncoderApp with the frozen config + ordered options
  * container = struct.pack("<HH", orig_w, orig_h) + Annex-B payload
  * DecoderApp --OutputBitDepth=8, yuv444p -> rgb24, PNG, BICUBIC upsample
"""
from __future__ import annotations

import hashlib
import io
import json
import struct
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(r"E:\SJTU\2026.9-2027.1\风格建模")
WORK = ROOT / "work" / "a6" / "baselines" / "vtm"
ASSETS = WORK / "assets"
SOURCE_DIR = ROOT / "experiments" / "kodak_style_routes" / "full24" / "input" / "sources"
PROTOCOL = ROOT / "results" / "A2-codec-demo" / "baselines" / "vvc_vtm_a_yuv444.e522834990c2.json"
REF_CSV = ROOT / "work" / "a6" / "ref" / "extension_vtm_qp46.csv"

DIMENSIONS = struct.Struct("<HH")
ANNEX_B = (b"\0\0\x01", b"\0\0\0\x01")

SOURCES = tuple(f"kodim{i:02d}" for i in range(1, 25))
# family -> (landscape (w, h), portrait (w, h))
FAMILIES = {
    "u128": ((128, 64), (64, 128)),
    "u96": ((96, 64), (64, 96)),
    "u64": ((64, 64), (64, 64)),
}
FAMILY_ORDER = ("u128", "u96", "u64")
QPS = (37, 42, 47, 51)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    return sha(Path(path).read_bytes())


def run(command, cwd, data=None):
    result = subprocess.run(command, cwd=str(cwd), input=data, capture_output=True)
    if result.returncode:
        raise RuntimeError(
            f"command failed ({result.returncode}): {command!r}\n"
            + (result.stdout + result.stderr).decode("utf-8", errors="replace")
        )
    return result.stdout


def load_protocol(path=PROTOCOL) -> dict:
    protocol = json.loads(Path(path).read_bytes())
    protocol["receipt_name"] = Path(path).name
    for field in ("encoder", "decoder", "config", "ffmpeg"):
        p = Path(protocol[field]).resolve()
        if sha_file(p) != protocol[field + "_sha256"]:
            raise ValueError(f"Track A tool checksum mismatch: {p}")
        protocol[field] = str(p)
    return protocol


def load_reference_rows(path=REF_CSV) -> dict:
    """source -> csv row dict from the archived s0.25_qp46 ground truth."""
    import csv

    with open(path, newline="", encoding="utf-8") as handle:
        return {row["source"]: row for row in csv.DictReader(handle)}


def content_size(family: str, size) -> tuple[int, int]:
    width, height = size
    landscape, portrait = FAMILIES[family]
    if width > height:
        return landscape
    if width < height:
        return portrait
    return portrait  # square sources do not occur in Kodak24


def encode_variant(source: str, target: tuple[int, int], qp: int, protocol: dict,
                   dest_dir: Path) -> dict:
    """Resample -> YUV444 -> VTM -> container -> decode -> PNG at original size."""
    reference = SOURCE_DIR / f"{source}.png"
    reference_bytes = reference.read_bytes()
    with Image.open(io.BytesIO(reference_bytes)) as original:
        width, height = original.size
        rgb = original.convert("RGB").resize(target, Image.Resampling.BICUBIC)

    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    stream = (dest_dir / f"{source}.bin").resolve()
    image = (dest_dir / f"{source}.png").resolve()
    sw, sh = target
    expected_bytes = sw * sh * 3
    raw_input = ["-f", "rawvideo", "-video_size", f"{sw}x{sh}"]
    frame = ["-i", "pipe:0", "-frames:v", "1"]
    ffmpeg = [protocol["ffmpeg"], "-hide_banner", "-loglevel", "error", "-filter_threads", "1"]

    with tempfile.TemporaryDirectory(prefix="vtm-", dir=dest_dir) as scratch:
        stage = Path(scratch)
        yuv = run([*ffmpeg, *raw_input, "-pixel_format", "rgb24", *frame,
                   "-vf", protocol["rgb_to_yuv"], "-pix_fmt", "yuv444p",
                   "-threads", "1", "-f", "rawvideo", "pipe:1"], stage, rgb.tobytes())
        if len(yuv) != expected_bytes:
            raise ValueError(f"Invalid YUV444 input length for {source} {target}")
        (stage / "input.yuv").write_bytes(yuv)
        (stage / "encoder.cfg").write_bytes(Path(protocol["config"]).read_bytes())
        run([protocol["encoder"], "-c", "encoder.cfg", "-i", "input.yuv", "-b", "raw.bin",
             "-wdt", str(sw), "-hgt", str(sh), "-q", str(qp),
             *protocol["encoder_options"]], stage)
        payload = (stage / "raw.bin").read_bytes()
        if not payload.startswith(ANNEX_B):
            raise ValueError(f"Invalid Annex B stream: {source} {target} qp{qp}")
        pending = stage / "frame.bin"
        pending.write_bytes(DIMENSIONS.pack(width, height) + payload)

        # The receiver reconstructs dimensions from the exact persisted container.
        packet = pending.read_bytes()
        target_size = DIMENSIONS.unpack_from(packet)
        (stage / "receiver.bin").write_bytes(packet[DIMENSIONS.size:])
        run([protocol["decoder"], "-b", "receiver.bin", "-o", "decoded.yuv",
             *protocol["decoder_options"]], stage)
        decoded = (stage / "decoded.yuv").read_bytes()
        if len(decoded) != expected_bytes:
            raise ValueError(f"Invalid YUV444 reconstruction length: {source} {target} qp{qp}")
        png = run([*ffmpeg, *raw_input, "-pixel_format", "yuv444p", *frame,
                   "-vf", protocol["yuv_to_rgb"], "-pix_fmt", "rgb24", "-threads", "1",
                   "-c:v", "png", "-f", "image2pipe", "pipe:1"], stage, decoded)
        reconstruction = stage / "decoded.png"
        with Image.open(io.BytesIO(png)) as low:
            if low.size != target:
                raise ValueError(
                    f"VTM RGB dimensions differ from content size: {low.size} != {target}")
            low.convert("RGB").resize(target_size, Image.Resampling.BICUBIC).save(reconstruction)
        reconstruction.replace(image)
        pending.replace(stream)

    bitstream_bytes = len(packet)
    return dict(
        source=source,
        stream=stream,
        image=image,
        bitstream_bytes=bitstream_bytes,
        bpp=bitstream_bytes * 8 / (width * height),
        sha256=sha(image.read_bytes()),
        bitstream_sha256=sha(packet),
        reference_sha256=sha(reference_bytes),
        width=width,
        height=height,
        encoded_width=sw,
        encoded_height=sh,
        container_header_bytes=DIMENSIONS.size,
        vtm_payload_bytes=len(payload),
        track_a_protocol=protocol["receipt_name"],
        qp=qp,
    )
