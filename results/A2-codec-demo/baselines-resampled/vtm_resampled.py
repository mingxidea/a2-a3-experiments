"""Run the Track A VTM 24.0 BT.709 pipeline at reduced spatial dimensions."""
import argparse
import hashlib
import io
import json
import struct
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCES = ("kodim03", "kodim13", "kodim23")
MATRIX = {75: (37, 42, 47), 50: (32, 37, 42, 47), 25: (27, 32, 37, 42)}
TRACK_A = HERE.parent / "baselines/vvc_vtm_a_yuv444.e522834990c2.json"
SOURCE_DIR = ROOT / "experiments/kodak_style_routes/full24/input/sources"
DIMENSIONS = struct.Struct("<HH")
ANNEX_B = (b"\0\0\x01", b"\0\0\0\x01")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(command, cwd, data=None):
    result = subprocess.run(command, cwd=cwd, input=data, capture_output=True)
    if result.returncode:
        raise RuntimeError((result.stdout + result.stderr).decode("utf-8", errors="replace"))
    return result.stdout


def encode(source, percent, qp, protocol):
    setting = f"s{percent/100:.2f}_qp{qp}"
    reference = SOURCE_DIR / f"{source}.png"
    reference_bytes = reference.read_bytes()
    with Image.open(io.BytesIO(reference_bytes)) as original:
        width, height = original.size
        scaled = (round(width * percent / 100), round(height * percent / 100))
        if any(d % 64 for d in scaled):
            raise ValueError(f"Expected dimensions divisible by 64: {scaled}")
        rgb = original.convert("RGB").resize(scaled, Image.Resampling.BICUBIC)

    dest = HERE / "vtm" / setting / source
    dest.parent.mkdir(parents=True, exist_ok=True)
    stream = dest.with_suffix(".bin")
    image = dest.with_suffix(".png")
    sw, sh = scaled
    ffmpeg = [protocol["ffmpeg"], "-hide_banner", "-loglevel", "error", "-filter_threads", "1"]
    raw_input = ["-f", "rawvideo", "-video_size", f"{sw}x{sh}"]
    frame = ["-i", "pipe:0", "-frames:v", "1"]
    with tempfile.TemporaryDirectory(prefix="vtm-", dir=dest.parent) as scratch:
        stage = Path(scratch)
        yuv = run([*ffmpeg, *raw_input, "-pixel_format", "rgb24", *frame,
                   "-vf", protocol["rgb_to_yuv"], "-pix_fmt", "yuv444p",
                   "-threads", "1", "-f", "rawvideo", "pipe:1"], stage, rgb.tobytes())
        expected_bytes = sw * sh * 3
        if len(yuv) != expected_bytes:
            raise ValueError(f"Invalid YUV444 input length for {source}/{setting}")
        (stage / "input.yuv").write_bytes(yuv)
        (stage / "encoder.cfg").write_bytes(Path(protocol["config"]).read_bytes())
        run([protocol["encoder"], "-c", "encoder.cfg", "-i", "input.yuv", "-b", "raw.bin",
             "-wdt", str(sw), "-hgt", str(sh), "-q", str(qp), *protocol["encoder_options"]], stage)
        payload = (stage / "raw.bin").read_bytes()
        if not payload.startswith(ANNEX_B):
            raise ValueError(f"Invalid Annex B stream: {source}/{setting}")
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
            raise ValueError(f"Invalid YUV444 reconstruction length for {source}/{setting}")
        png = run([*ffmpeg, *raw_input, "-pixel_format", "yuv444p", *frame,
                   "-vf", protocol["yuv_to_rgb"], "-pix_fmt", "rgb24", "-threads", "1",
                   "-c:v", "png", "-f", "image2pipe", "pipe:1"], stage, decoded)
        reconstruction = stage / "decoded.png"
        with Image.open(io.BytesIO(png)) as low:
            if low.size != scaled:
                raise ValueError(f"VTM RGB dimensions differ from scaled dimensions: {source}/{setting}")
            low.convert("RGB").resize(target_size, Image.Resampling.BICUBIC).save(reconstruction)
        reconstruction.replace(image)
        pending.replace(stream)

    return dict(source=source, codec="vtm_yuv444_resampled", scale=percent/100, setting=setting,
                image=image.relative_to(ROOT).as_posix(), reference=reference.relative_to(ROOT).as_posix(),
                stream=stream.relative_to(ROOT).as_posix(), bitstream_bytes=len(packet),
                bpp=len(packet)*8/(width*height), sha256=sha(image.read_bytes()),
                bitstream_sha256=sha(packet), reference_sha256=sha(reference_bytes),
                width=width, height=height, encoded_width=sw, encoded_height=sh,
                container_header_bytes=DIMENSIONS.size, vtm_payload_bytes=len(payload),
                track_a_protocol=protocol["receipt_name"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--track-a-protocol", type=Path, default=TRACK_A)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    protocol = json.loads(args.track_a_protocol.read_bytes())
    protocol["receipt_name"] = args.track_a_protocol.name
    for field in ("encoder", "decoder", "config", "ffmpeg"):
        path = Path(protocol[field]).resolve()
        if sha(path.read_bytes()) != protocol[field + "_sha256"]:
            raise ValueError(f"Track A tool checksum mismatch: {path}")
        protocol[field] = str(path)
    rows = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(encode, source, scale, qp, protocol) for source in SOURCES
                for scale, qps in MATRIX.items() for qp in qps]
        for job in as_completed(jobs):
            row = job.result()
            print(row["source"], row["setting"], f'{row["bpp"]:.8f}', flush=True)
            rows.append(row)
    pending = HERE / "vtm" / "manifest.tmp"
    pending.write_text(json.dumps(sorted(rows, key=lambda r: (r["source"], r["setting"])),
                                  indent=2) + "\n", encoding="utf-8")
    pending.replace(HERE / "vtm.json")


if __name__ == "__main__":
    main()
