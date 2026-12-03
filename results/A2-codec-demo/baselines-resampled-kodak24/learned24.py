"""Encode and independently decode the fixed Kodak CompressAI resampling grid."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SOURCES = tuple(f"kodim{i:02}" for i in range(1, 25) if i not in (3, 13, 23))
MODELS = {"mbt2018": 1, "cheng2020-anchor": 2}
SCALES = {0.75: (1, 2), 0.50: (1, 2, 3), 0.25: (1, 2)}
SOURCE_DIR = Path("experiments/kodak_style_routes/full24/input/sources")
# Magic, model ID, quality, original W/H, coded W/H, latent H/W, Y/Z byte lengths.
HEADER = struct.Struct(">4sBBHHHHHHII")
MAGIC = b"CAS1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def packet(path, codec, quality, original, dimensions, code):
    (y,), (z,) = code["strings"]
    path.parent.mkdir(parents=True, exist_ok=True)
    data = HEADER.pack(MAGIC, MODELS[codec], quality, *original, *dimensions,
                       *code["shape"], len(y), len(z)) + y + z
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def read_packet(path, codec, quality, original, dimensions):
    data = path.read_bytes()
    magic, model, q, ow, oh, w, h, sy, sx, y_len, z_len = HEADER.unpack_from(data)
    if (magic, model, q, (ow, oh), (w, h)) != (
            MAGIC, MODELS[codec], quality, original, dimensions):
        raise ValueError(f"Invalid CompressAI header in {path}")
    if min(sy, sx, y_len, z_len) <= 0 or HEADER.size + y_len + z_len != len(data):
        raise ValueError(f"Invalid CompressAI payload lengths in {path}")
    boundary = HEADER.size + y_len
    return [[data[HEADER.size:boundary]], [data[boundary:]]], (sy, sx)


def run(repo, output, phase, threads):
    import compressai
    from compressai.zoo import image_models
    from compressai.zoo.image import model_urls
    import torch

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    compressai.set_entropy_coder("ans")
    print(f"{phase} PID {__import__('os').getpid()} CompressAI {compressai.__version__} "
          f"torch {torch.__version__} ANS CPU {threads} threads", flush=True)
    rows = []
    with torch.inference_mode():
        for codec in MODELS:
            for quality in (1, 2, 3):
                checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / Path(
                    model_urls[codec]["mse"][quality]).name
                checkpoint_hash = sha(checkpoint)
                if not checkpoint_hash.startswith(checkpoint.name.split("-")[-1].split(".")[0]):
                    raise ValueError(f"Official checkpoint hash mismatch in {checkpoint}")
                model = image_models[codec](quality=quality, metric="mse", pretrained=True).cpu().eval()
                model.update(force=True)
                for scale, qualities in SCALES.items():
                    if quality not in qualities:
                        continue
                    setting = f"s{scale:.2f}_q{quality}"
                    method = codec + "_resampled"
                    for source in SOURCES:
                        reference = SOURCE_DIR / f"{source}.png"
                        record = output / "learned" / method / setting / source
                        stream = record.with_suffix(".bin")
                        image = record.with_suffix(".png")
                        receipt = record.with_suffix(".json")
                        with Image.open(repo / reference) as source_image:
                            original = source_image.size
                            dimensions = tuple(round(d * scale) for d in original)
                            if sorted(original) != [512, 768] or any(d % 64 for d in dimensions):
                                raise ValueError(f"Unexpected Kodak or scaled dimensions for {reference}")
                            if phase == "encode":
                                if stream.is_file():
                                    read_packet(stream, codec, quality, original, dimensions)
                                    continue
                                rgb = source_image.convert("RGB").resize(dimensions, Image.Resampling.BICUBIC)
                                x = torch.from_numpy(np.array(rgb)).permute(2, 0, 1)[None].float() / 255
                                packet(repo / stream, codec, quality, original, dimensions, model.compress(x))
                                continue
                        if receipt.is_file() and image.is_file():
                            previous = json.loads(receipt.read_bytes())
                            if (previous["checkpoint_sha256"] == checkpoint_hash and
                                    previous["reference_sha256"] == sha(repo / reference) and
                                    previous["bitstream_sha256"] == sha(stream) and
                                    previous["sha256"] == sha(image)):
                                rows.append(previous)
                                continue
                        strings, shape = read_packet(repo / stream, codec, quality, original, dimensions)
                        xhat = model.decompress(strings, shape)["x_hat"][0]
                        if xhat.shape != (3, dimensions[1], dimensions[0]) or not torch.isfinite(xhat).all():
                            raise ValueError(f"Invalid reconstruction from {stream}")
                        pixels = xhat.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).numpy()
                        enlarged = Image.fromarray(pixels).resize(original, Image.Resampling.BICUBIC)
                        enlarged.save(repo / image)
                        size = (repo / stream).stat().st_size
                        bpp = 8 * size / (original[0] * original[1])
                        rows.append(dict(source=source, codec=method, scale=scale, setting=setting,
                                         image=image.as_posix(), reference=(repo / reference).as_posix(),
                                         stream=stream.as_posix(), bitstream_bytes=size, bpp=bpp,
                                         sha256=sha(repo / image), bitstream_sha256=sha(repo / stream),
                                         reference_sha256=sha(repo / reference), checkpoint_sha256=checkpoint_hash,
                                         width=original[0], height=original[1],
                                         coded_width=dimensions[0], coded_height=dimensions[1]))
                        temporary = receipt.with_suffix(".tmp")
                        temporary.write_text(json.dumps(rows[-1]), encoding="utf-8")
                        temporary.replace(receipt)
                        print(source, method, setting, f"{bpp:.6f} bpp", flush=True)
    if phase == "decode":
        if len(rows) != 294:
            raise RuntimeError(f"Expected 294 CompressAI rows, got {len(rows)}")
        destination = output / "learned-new.json"
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        temporary.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parents[2])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--phase", choices=("encode", "decode"))
    args = parser.parse_args()
    if args.phase:
        run(args.repo.resolve(), args.data.resolve(), args.phase, args.threads)
    else:
        for phase in ("encode", "decode"):
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--repo", str(args.repo.resolve()),
                            "--threads", str(args.threads), "--data", str(args.data.resolve()), "--phase", phase], check=True)
