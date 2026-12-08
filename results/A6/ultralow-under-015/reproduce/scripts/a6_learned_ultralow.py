"""A6 ultra-low-rate CompressAI resampled baselines on Kodak24 (CPU only).

The packet mechanics are copied verbatim from the A5 extension encoder
(results/A5/kodak24-pareto-8rate/encode_learned_extension.py) and from the
archived module it imported as ``arch``
(results/A2-codec-demo/baselines-resampled-kodak24/learned24.py):
same ``CAS1`` 26-byte header, same right/bottom edge-replicate padding to the
64-pixel grid, same crop-the-padding then BICUBIC-upsample reconstruction,
same ``compressai.set_entropy_coder("ans")`` / deterministic-algorithms setup.
Only the coded content geometry differs (``u96`` / ``u64`` instead of 1/8).

Phases
  gate0        reproduce two archived A5 s1of8_q1 points and diff them
  encode       build the .bin packets for every ultra-low setting
  decode       independent process: re-read packets, decompress, save PNGs, CSV
"""
import argparse
import csv
import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# ---------------------------------------------------------------- constants
MODELS = {"mbt2018": 1, "cheng2020-anchor": 2}
# Magic, model ID, quality, original W/H, coded W/H, latent H/W, Y/Z byte lengths.
HEADER = struct.Struct(">4sBBHHHHHHII")
MAGIC = b"CAS1"

REFDIR = Path("/root/cloud-storage/A3-kodak24-lowrate-20261205/results/reference")
A5 = Path("/root/repo/results/A5/kodak24-pareto-8rate")
ARCHIVED_ASSETS = A5 / "extension-assets" / "learned"
ROOT = Path("/root/a6")
GATE0 = ROOT / "gate0"
LEARNED = Path("/root/a6/baselines/learned")
ASSETS = LEARNED / "assets"
CSV_OUT = LEARNED / "baselines_learned_ultralow.csv"

SOURCES = [f"kodim{i:02}" for i in range(1, 25)]
QUALITIES = (1, 2)
# Landscape 768x512 content sizes; portrait 512x768 swaps them.
# u48 was added after u96/u64 showed that no u96/u64 setting reaches 0.005 bpp on all
# 24 sources: CompressAI quality index grows with rate, so q2/q3 are *higher* rate than
# q1 and cannot help the ultra-low end; a smaller content family can.
FAMILIES = {"u96": (96, 64), "u64": (64, 64), "u48": (48, 48)}
# (family, quality) pairs actually encoded.  u48 runs at q1 only (the ultra-low end);
# u96/u64 keep both qualities so the 0.0075 / 0.010 / 0.015 bpp budgets stay covered.
SETTINGS = [("u96", 1), ("u96", 2), ("u64", 1), ("u64", 2), ("u48", 1)]
VARIANT = "a6_ultralow"
CODECS = tuple(MODELS)
COLUMNS = ["source", "base_codec", "codec", "setting", "variant", "family", "scale",
           "image", "reference", "sha256", "reference_sha256", "bitstream_sha256",
           "bitstream_bytes", "bpp", "checkpoint_sha256", "width", "height",
           "coded_width", "coded_height", "padded_width", "padded_height",
           "decode_pid", "quality"]


# ------------------------------------------------------------- packet I/O
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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


# ------------------------------------------------------------- geometry
def content_size(family, original):
    """Landscape content size as listed; portrait sources swap it."""
    w, h = FAMILIES[family]
    return (w, h) if original[0] > original[1] else (h, w)


def padded_size(size):
    return tuple((v + 63) // 64 * 64 for v in size)


# ------------------------------------------------------------- runtime
def configure():
    import compressai
    import torch
    if torch.cuda.is_available():  # never touch the GPU
        raise RuntimeError("CUDA visible; refusing to run")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    compressai.set_entropy_coder("ans")
    return compressai, torch


def checkpoint_info(codec, quality):
    import torch
    from compressai.zoo.image import model_urls
    name = Path(model_urls[codec]["mse"][quality]).name
    path = Path(torch.hub.get_dir()) / "checkpoints" / name
    digest = sha(path)
    if not digest.startswith(name.split("-")[-1].split(".")[0]):
        raise ValueError(f"Official checkpoint hash mismatch in {path}")
    return digest, name


def load_model(codec, quality):
    from compressai.zoo import image_models
    model = image_models[codec](quality=quality, metric="mse", pretrained=True).cpu().eval()
    model.update(force=True)
    return model


def read_source(ref):
    with Image.open(ref) as im:
        return im.size, im.convert("RGB").copy()


def encode_one(torch, model, codec, quality, ref, coded, out_bin):
    """Resize -> edge-replicate pad to 64-grid -> compress -> CAS1 packet."""
    original, rgb = read_source(ref)
    padded = padded_size(coded)
    small = rgb.resize(coded, Image.Resampling.BICUBIC)
    x = torch.from_numpy(np.array(small)).permute(2, 0, 1)[None].float() / 255
    x = torch.nn.functional.pad(
        x, (0, padded[0] - coded[0], 0, padded[1] - coded[1]), mode="replicate")
    packet(out_bin, codec, quality, original, coded, model.compress(x))
    return original, coded, padded


def decode_one(torch, model, codec, quality, ref, coded, in_bin, out_png):
    """Re-read the packet, decompress, crop the padding, BICUBIC upsample."""
    original, _ = read_source(ref)
    padded = padded_size(coded)
    strings, shape = read_packet(in_bin, codec, quality, original, coded)
    x = model.decompress(strings, shape)["x_hat"][0]
    if tuple(x.shape) != (3, padded[1], padded[0]):
        raise AssertionError(f"decoded {tuple(x.shape)} != padded {(3, padded[1], padded[0])}")
    if not torch.isfinite(x).all():
        raise AssertionError(f"non-finite reconstruction from {in_bin}")
    x = x[:, :coded[1], :coded[0]].clamp(0, 1)
    if tuple(x.shape) != (3, coded[1], coded[0]):
        raise AssertionError(f"cropped {tuple(x.shape)} != coded {(3, coded[1], coded[0])}")
    pixels = x.mul(255).round().byte().permute(1, 2, 0).numpy()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).resize(original, Image.Resampling.BICUBIC).save(out_png)
    return original


# ------------------------------------------------------------- phases
def gate0_encode():
    compressai, torch = configure()
    print("gate0-encode pid", os.getpid(), "compressai", compressai.__version__,
          "torch", torch.__version__, flush=True)
    out = []
    with torch.inference_mode():
        for codec, quality, divisor in (("mbt2018", 1, 8), ("cheng2020-anchor", 1, 8)):
            model = load_model(codec, quality)
            src = "kodim01"
            ref = REFDIR / f"{src}.png"
            original = read_source(ref)[0]
            coded = tuple(round(v / divisor) for v in original)
            base = GATE0 / codec / f"s1of{divisor}_q{quality}" / src
            o, c, p = encode_one(torch, model, codec, quality, ref, coded,
                                 base.with_suffix(".bin"))
            out.append(dict(codec=codec, quality=quality, source=src, setting=f"s1of{divisor}_q{quality}",
                            divisor=divisor, original=list(o), coded=list(c), padded=list(p), pid=os.getpid(),
                            stream=base.with_suffix(".bin").as_posix()))
            print("encoded", codec, src, c, p, flush=True)
    (ROOT / "gate0_encode.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def gate0_decode():
    compressai, torch = configure()
    print("gate0-decode pid", os.getpid(), flush=True)
    out = []
    with torch.inference_mode():
        for codec, quality, divisor in (("mbt2018", 1, 8), ("cheng2020-anchor", 1, 8)):
            model = load_model(codec, quality)
            src = "kodim01"
            ref = REFDIR / f"{src}.png"
            original = read_source(ref)[0]
            coded = tuple(round(v / divisor) for v in original)
            base = GATE0 / codec / f"s1of{divisor}_q{quality}" / src
            decode_one(torch, model, codec, quality, ref, coded,
                       base.with_suffix(".bin"), base.with_suffix(".png"))
            out.append(dict(codec=codec, quality=quality, source=src,
                            setting=f"s1of{divisor}_q{quality}",
                            image=base.with_suffix(".png").as_posix(),
                            decode_pid=os.getpid(), pid=os.getpid()))
            print("decoded", codec, src, flush=True)
    (ROOT / "gate0_decode.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def gate0_compare():
    import compressai
    import torch
    archived = {}
    with (A5 / "extension_learned_8.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            archived[(r["base_codec"], r["setting"], r["source"])] = r
    enc = {d["codec"]: d for d in json.loads((ROOT / "gate0_encode.json").read_text())}
    dec = {d["codec"]: d for d in json.loads((ROOT / "gate0_decode.json").read_text())}
    report = {"gate0_status": None, "archived_csv": str(A5 / "extension_learned_8.csv"),
              "compressai_version": compressai.__version__, "torch_version": torch.__version__,
              "cases": []}
    all_ok = True
    for codec in ("mbt2018", "cheng2020-anchor"):
        e, d = enc[codec], dec[codec]
        a = archived[(codec, "s1of8_q1", "kodim01")]
        stream = Path(e["stream"])
        png = Path(d["image"])
        arc_png = ARCHIVED_ASSETS / codec / "s1of8_q1" / "kodim01.png"
        arc_bin = ARCHIVED_ASSETS / codec / "s1of8_q1" / "kodim01.bin"

        my_bin = sha(stream)
        my_png = sha(png)
        my_bytes = stream.stat().st_size
        bpp = my_bytes * 8 / (e["original"][0] * e["original"][1])
        arc_bytes = int(a["bitstream_bytes"])
        arc_bpp = float(a["bpp"])

        diff = None
        if arc_png.is_file():
            mine = np.asarray(Image.open(png).convert("RGB"), dtype=np.int16)
            theirs = np.asarray(Image.open(arc_png).convert("RGB"), dtype=np.int16)
            if mine.shape == theirs.shape:
                diff = int(np.abs(mine - theirs).max())
            else:
                diff = f"shape mismatch {mine.shape} vs {theirs.shape}"
        ck, ck_name = checkpoint_info(codec, e["quality"])

        case = {
            "codec": codec, "setting": "s1of8_q1", "source": "kodim01",
            "quality": e["quality"], "divisor": e["divisor"],
            "original_wh": e["original"], "coded_wh": e["coded"], "padded_wh": e["padded"],
            "stream_sha256_mine": my_bin, "stream_sha256_archived": a["bitstream_sha256"],
            "stream_match": my_bin == a["bitstream_sha256"],
            "stream_bytes_mine": my_bytes, "stream_bytes_archived": arc_bytes,
            "archived_stream_on_disk_sha256": sha(arc_bin) if arc_bin.is_file() else None,
            "png_sha256_mine": my_png, "png_sha256_archived": a["sha256"],
            "png_match": my_png == a["sha256"],
            "bpp_mine": bpp, "bpp_archived": arc_bpp, "bpp_delta": bpp - arc_bpp,
            "max_abs_pixel_diff_vs_archived_png": diff,
            "archived_png": str(arc_png),
            "checkpoint_sha256": ck, "checkpoint_file": ck_name,
            "checkpoint_sha256_archived": a["checkpoint_sha256"],
            "checkpoint_match_archived": ck == a["checkpoint_sha256"],
            "reference_sha256": sha(REFDIR / "kodim01.png"),
            "reference_sha256_archived": a["reference_sha256"],
        }
        case["pass"] = bool(case["stream_match"] and case["png_match"])
        all_ok = all_ok and case["pass"]
        report["cases"].append(case)
        print(json.dumps({k: case[k] for k in (
            "codec", "stream_match", "png_match", "bpp_delta",
            "max_abs_pixel_diff_vs_archived_png")}, indent=1), flush=True)
    report["gate0_status"] = "PASS" if all_ok else "FAIL"
    (ROOT / "gate0.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("GATE0", report["gate0_status"], flush=True)


def gate0():
    for phase in ("gate0-encode", "gate0-decode"):
        subprocess.run([sys.executable, "-B", __file__, "--phase", phase], check=True)
    gate0_compare()


def settings_by_quality():
    out = {}
    for family, quality in SETTINGS:
        out.setdefault(quality, []).append(family)
    return out


def phase_encode():
    compressai, torch = configure()
    total = len(CODECS) * len(SETTINGS) * len(SOURCES)
    print("encode pid", os.getpid(), "compressai", compressai.__version__,
          "torch", torch.__version__, flush=True)
    with torch.inference_mode():
        for codec in CODECS:
            for quality, families in settings_by_quality().items():
                model = load_model(codec, quality)
                for family in families:
                    setting = f"{family}_q{quality}"
                    for src in SOURCES:
                        ref = REFDIR / f"{src}.png"
                        original = read_source(ref)[0]
                        coded = content_size(family, original)
                        out = ASSETS / codec / setting / f"{src}.bin"
                        encode_one(torch, model, codec, quality, ref, coded, out)
                print("encode", codec, "q", quality, "pid", os.getpid(), flush=True)
    print("ENCODE DONE", total, flush=True)


def phase_decode():
    compressai, torch = configure()
    print("decode pid", os.getpid(), "compressai", compressai.__version__,
          "torch", torch.__version__, flush=True)
    rows = []
    with torch.inference_mode():
        for codec in CODECS:
            for quality, families in settings_by_quality().items():
                ckpt, ckpt_name = checkpoint_info(codec, quality)
                model = load_model(codec, quality)
                for family in families:
                    setting = f"{family}_q{quality}"
                    for src in SOURCES:
                        ref = REFDIR / f"{src}.png"
                        original = read_source(ref)[0]
                        coded = content_size(family, original)
                        padded = padded_size(coded)
                        binp = ASSETS / codec / setting / f"{src}.bin"
                        pngp = ASSETS / codec / setting / f"{src}.png"
                        decode_one(torch, model, codec, quality, ref, coded, binp, pngp)
                        size = binp.stat().st_size
                        rows.append(dict(
                            source=src, base_codec=codec, codec=f"{codec}_resampled",
                            setting=setting, variant=VARIANT, family=family, scale=family,
                            image=pngp.relative_to(LEARNED).as_posix(),
                            reference=f"KODAK24_REFERENCE/{src}.png",
                            sha256=sha(pngp), reference_sha256=sha(ref),
                            bitstream_sha256=sha(binp), bitstream_bytes=size,
                            bpp=size * 8 / (original[0] * original[1]),
                            checkpoint_sha256=ckpt, width=original[0], height=original[1],
                            coded_width=coded[0], coded_height=coded[1],
                            padded_width=padded[0], padded_height=padded[1],
                            decode_pid=os.getpid(), quality=quality))
                print("decode", codec, "q", quality, "pid", os.getpid(), flush=True)
    if len(rows) != len(CODECS) * len(SETTINGS) * len(SOURCES):
        raise RuntimeError(f"unexpected row count {len(rows)}")
    tmp = CSV_OUT.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(CSV_OUT)
    print("DECODE DONE rows", len(rows), "->", CSV_OUT, flush=True)


PHASES = {"gate0": gate0, "gate0-encode": gate0_encode, "gate0-decode": gate0_decode,
          "gate0-compare": gate0_compare, "encode": phase_encode, "decode": phase_decode}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", required=True, choices=sorted(PHASES))
    PHASES[ap.parse_args().phase]()
