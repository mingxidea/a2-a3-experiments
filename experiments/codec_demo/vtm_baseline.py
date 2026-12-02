"""Measure VTM All-Intra elementary streams decoded with VTM DecoderApp."""

import argparse
import csv
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


ROOT = Path(__file__).resolve().parents[2]
KODAK = ROOT / "experiments/kodak_style_routes/full24/input/sources"
STYLED = ROOT / "results/A2/outputs"
OUT = ROOT / "results/A2-codec-demo/baselines"
DEMO_IDS = ("kodim03", "kodim13", "kodim23")
QPS = (22, 27, 32, 37, 42, 47, 51)
CODEC = "vtm_yuv444"
ENCODER_OPTIONS = (
    "--InputBitDepth=8", "--InternalBitDepth=8", "--InputChromaFormat=444",
    "--ChromaFormatIDC=444", "--TemporalSubsampleRatio=1", "-fr", "1", "-f", "1",
    "--VuiParametersPresent=1", "--ColourDescriptionPresent=1", "--ColourPrimaries=1",
    "--MatrixCoefficients=1", "--VideoFullRange=0",
)
DECODER_OPTIONS = ("--OutputBitDepth=8",)
RGB_TO_YUV = "scale=out_color_matrix=bt709:in_range=full:out_range=limited"
YUV_TO_RGB = "scale=in_color_matrix=bt709:in_range=limited:out_range=full"
FIELDS = (
    "track", "codec", "rel_id", "setting", "bitstream_bytes", "bpp", "psnr", "ssim",
    "liqe", "qualiclip", "qrealign", "source_path", "decoded_path", "sha256",
    "bitstream_path", "bitstream_sha256", "width", "height", "source_sha256", "run_signature",
)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def relative(path):
    return (path.relative_to(ROOT) if path.is_relative_to(ROOT) else path).as_posix()


def run(args, cwd=None, data=None):
    result = subprocess.run(args, cwd=cwd, input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode:
        output = (result.stdout + result.stderr).decode("utf-8", errors="replace")
        raise RuntimeError(f"{args[0]} exited with code {result.returncode}\n{output}")
    return result.stdout


def encode(args, rel_id, source, qp, source_sha, signature):
    source_data = source.read_bytes()
    if sha256(source_data) != source_sha:
        raise ValueError(f"Source PNG changed during run: {source}")
    with Image.open(io.BytesIO(source_data)) as image:
        width, height = image.size
        reference = np.asarray(image.convert("RGB"))
    dest = args.output / CODEC / f"qp{qp}" / rel_id
    dest.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = [args.ffmpeg, "-hide_banner", "-loglevel", "error", "-filter_threads", "1"]
    dimensions = f"{width}x{height}"
    with tempfile.TemporaryDirectory(prefix="vtm-", dir=dest.parent) as folder:
        stage = Path(folder)
        raw = run([*ffmpeg, "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", dimensions,
                   "-i", "pipe:0", "-frames:v", "1", "-vf", RGB_TO_YUV, "-pix_fmt", "yuv444p",
                   "-threads", "1", "-f", "rawvideo", "pipe:1"], data=reference.tobytes())
        expected = width * height * 3
        if len(raw) != expected:
            raise ValueError(f"Invalid 8-bit YUV444 input size for {rel_id}")
        (stage / "input.yuv").write_bytes(raw)
        (stage / "encoder.cfg").write_bytes(args.config.read_bytes())
        run([args.encoder, "-c", "encoder.cfg", "-i", "input.yuv", "-b", "stream.bin",
             "-wdt", str(width), "-hgt", str(height), "-q", str(qp), *ENCODER_OPTIONS], cwd=stage)
        stream = stage / "stream.bin"
        payload = stream.read_bytes()
        if not payload.startswith((b"\x00\x00\x01", b"\x00\x00\x00\x01")):
            raise ValueError(f"VTM did not write an Annex B VVC stream for {rel_id} QP {qp}")
        run([args.decoder, "-b", "stream.bin", "-o", "decoded.yuv", *DECODER_OPTIONS], cwd=stage)
        decoded = (stage / "decoded.yuv").read_bytes()
        if len(decoded) != expected:
            raise ValueError(f"Invalid 8-bit YUV444 output size for {rel_id} QP {qp}")
        png = run([*ffmpeg, "-f", "rawvideo", "-pixel_format", "yuv444p", "-video_size", dimensions,
                   "-i", "pipe:0", "-frames:v", "1", "-vf", YUV_TO_RGB, "-pix_fmt", "rgb24",
                   "-threads", "1", "-c:v", "png", "-f", "image2pipe", "pipe:1"], data=decoded)
        with Image.open(io.BytesIO(png)) as image:
            if image.size != (width, height):
                raise ValueError(f"Invalid RGB dimensions for {rel_id} QP {qp}")
            reconstruction = np.asarray(image.convert("RGB"))
        psnr = peak_signal_noise_ratio(reference, reconstruction, data_range=255)
        ssim = structural_similarity(reference, reconstruction, data_range=255, channel_axis=-1,
                                     gaussian_weights=True, use_sample_covariance=False)
        decoded_path = dest.with_suffix(".png")
        bitstream_path = dest.with_suffix(".bin")
        png_path = stage / "decoded.png"
        png_path.write_bytes(png)
        stream.replace(bitstream_path)
        png_path.replace(decoded_path)
    return dict(track=args.track.upper(), codec=CODEC, rel_id=rel_id, setting=f"qp{qp}",
                bitstream_bytes=len(payload), bpp=8 * len(payload) / (width * height),
                psnr=psnr, ssim=ssim, source_path=relative(source), decoded_path=relative(decoded_path),
                sha256=sha256(png), bitstream_path=relative(bitstream_path), bitstream_sha256=sha256(payload),
                width=width, height=height, source_sha256=source_sha, run_signature=signature)


def intact(row, source_sha, signature):
    if not row or row["source_sha256"] != source_sha or row["run_signature"] != signature:
        return False
    stream = ROOT / row["bitstream_path"]
    png = ROOT / row["decoded_path"]
    if not (stream.is_file() and png.is_file()):
        return False
    payload = stream.read_bytes()
    return (len(payload) == int(row["bitstream_bytes"])
            and sha256(payload) == row["bitstream_sha256"]
            and sha256(png.read_bytes()) == row["sha256"])


def write_rows(path, rows):
    pending = path.with_suffix(".tmp")
    with pending.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows[key] for key in sorted(rows))
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--decoder", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path, required=True)
    parser.add_argument("--track", choices=("a", "b"), default="a")
    parser.add_argument("--all-sources", action="store_true", help="Use all 24 Kodak sources")
    parser.add_argument("--sources", nargs="+", help="Use specified Kodak IDs in either track")
    parser.add_argument("--styles", nargs="+", help="Exact A2 PNG stems for Track B")
    parser.add_argument("--output", type=Path, default=OUT, help="Baseline output directory")
    parser.add_argument("--qps", type=int, nargs="+", default=QPS)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1 or any(not 0 <= qp <= 63 for qp in args.qps):
        parser.error("Use at least one job and QPs within 0–63")
    if args.track == "a" and args.styles:
        parser.error("Style selection is available for Track B")
    args.output = args.output.resolve()
    if args.output.is_relative_to((ROOT / "results/A2").resolve()):
        parser.error("Outputs must be written outside results/A2")
    for name in ("encoder", "decoder", "config", "ffmpeg"):
        path = getattr(args, name).absolute()
        if not path.is_file():
            parser.error(f"Missing {name}: {path}")
        setattr(args, name, path)
    sources = args.sources or ([f"kodim{i:02}" for i in range(1, 25)] if args.all_sources else DEMO_IDS)
    for ident in sources:
        if ident not in {f"kodim{i:02}" for i in range(1, 25)}:
            parser.error(f"Invalid Kodak source ID: {ident}")
    images = {}
    for ident in sources:
        if args.track == "a":
            images[ident] = KODAK / f"{ident}.png"
        else:
            paths = {p.stem: p for p in sorted((STYLED / ident).glob("*.png"))}
            if not paths or (args.styles and set(args.styles) - paths.keys()):
                parser.error(f"Missing requested style image(s) for {ident}")
            images.update({f"{ident}/{style}": paths[style] for style in (args.styles or paths)})
    hashes = {ident: sha256(path.read_bytes()) for ident, path in images.items()}
    provenance = {f"{name}_sha256": sha256(getattr(args, name).read_bytes())
                  for name in ("encoder", "decoder", "config", "ffmpeg")}
    provenance.update(encoder_options=ENCODER_OPTIONS, decoder_options=DECODER_OPTIONS,
                      rgb_to_yuv=RGB_TO_YUV, yuv_to_rgb=YUV_TO_RGB)
    signature = sha256(json.dumps(provenance, sort_keys=True).encode("utf-8"))
    for name in ("encoder", "decoder", "config", "ffmpeg"):
        provenance[name] = str(getattr(args, name))
    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.output / f"vvc_vtm_{args.track}_yuv444.csv"
    provenance_path = csv_path.with_suffix(f".{signature[:12]}.json")
    provenance_path.write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = {}
    if csv_path.exists():
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = {(r["rel_id"], r["setting"]): r for r in csv.DictReader(stream)}
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = {}
        for qp in dict.fromkeys(args.qps):
            for ident, path in images.items():
                key = (ident, f"qp{qp}")
                if not intact(rows.get(key), hashes[ident], signature):
                    task = pool.submit(encode, args, ident, path, qp, hashes[ident], signature)
                    jobs[task] = key
        for task in as_completed(jobs):
            key = jobs[task]
            row = task.result()
            rows[key] = row
            write_rows(csv_path, rows)
            print(f"{args.track.upper()} {key[0]} {key[1]} {row['bpp']:.6f} bpp", flush=True)
    print(f"{len(rows)} rows in {csv_path}", flush=True)


if __name__ == "__main__":
    main()
