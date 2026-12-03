"""Audit frozen Kodak24 wire assets and build rate-ladder contact sheets."""
import argparse
from collections import Counter
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import struct
import sys
import zlib

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ORIGINALS = REPO / "experiments/kodak_style_routes/full24/input"
SOURCES = tuple(f"kodim{i:02d}" for i in range(1, 25))
STYLES = "Vector Pop_Art LEGO Line Poly Origami Oil_Painting 3D_Chibi Rick_Morty Ghibli".split()
WIRE_IDS = "3D_Chibi American_Cartoon Chinese_Ink Clay_Toy Fabric Ghibli Irasutoya Jojo LEGO Line Macaron Oil_Painting Origami Paper_Cutting Picasso Pixel Poly Pop_Art Rick_Morty Snoopy Van_Gogh Vector".split()
REUSED = {"kodim03", "kodim13", "kodim23"}
LIMITS = {"R020": 983, "R055": 2703, "R120": 5898, "R160": 7864}
FIT_PROTOCOL = {"R020": (.020, 1.), "R055": (.055, .3), "R120": (.120, .044), "R160": (.160, .018)}
METRICS = ("psnr_db", "ms_ssim", "lpips", "dists", "dinov2", "clip_i", "liqe", "qrealign",
           "topiq_nr", "qualiclip", "csd", "target_rank", "style_topiq_nr", "style_topiq_fr_v1", "style_topiq_fr_v2")
PREFIX = struct.Struct("<4sHH")
WIRE = struct.Struct(">BI")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def signed(data):
    return data + hashlib.sha256(data).digest()


def segments(raw):
    magic, h, c = PREFIX.unpack_from(raw)
    p = PREFIX.size
    if magic != b"A3R3" or len(raw) < p + h + c + 40 or signed(raw[:-32]) != raw:
        raise ValueError("Malformed or unsigned A3R3 content packet")
    return zlib.decompress(raw[p:p+h]), raw[p+h:p+h+c], raw[p+h+c:-32]


def legacy_decoder(directory):
    spec = importlib.util.spec_from_file_location("kodak_audit_codec", directory / "codec.py")
    codec = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(codec)
    codec.initialize()

    def decode(raw):
        header, cdf, rans = segments(raw)
        r2 = signed(PREFIX.pack(b"A3R2", len(header), len(cdf)) + header + cdf + rans)
        return codec.decode(r2)[1]

    return decode


def keyset(sources, tags):
    return {(source, tag, style) for source in sources for tag in tags for style in STYLES}


def load_rows(root, legacy):
    phases = ("header-ablation/r020",) if legacy else ("stage-1a", "stage-1b")
    result = {}
    for phase in phases:
        path = root / phase / "rows.json"
        if not path.is_file():
            continue
        for row in json.loads(path.read_bytes()):
            key = (row["source"], row["tag"], row["style"])
            if key in result or (not legacy and (row["tag"] == "R160") != (phase == "stage-1b")):
                raise ValueError(f"Duplicate or misplaced row {key}")
            result[key] = row
    return result


def frames(raw):
    pos = 0
    while pos < len(raw):
        kind, length = WIRE.unpack_from(raw, pos)
        pos += WIRE.size
        if pos + length > len(raw):
            raise ValueError("Truncated wire frame")
        yield kind, raw[pos:pos + length]
        pos += length


def check_content(root, source, tag, size, seed_hash, seed_packet_hash, decode, legacy):
    fit_root = root / ("header-ablation/fit" if legacy else "fit")
    folder = fit_root / f"{source}-{tag}"
    raw = (folder / "content.bin").read_bytes()
    training = json.loads((folder / "training.json").read_bytes())
    header = json.loads(segments(raw)[0])
    target, weight = FIT_PROTOCOL[tag]
    assert len(raw) + 11 <= LIMITS[tag] and training["measured_bpp"] == (len(raw) + 11) * 8 / 393216
    assert (training["steps"], training["target"], training["lambda_rate"]) == (80, target, weight)
    assert [row["step"] for row in training["candidates"]] == [40, 60, 80]
    assert training["initial_theta_sha256"] == seed_hash and training["initial_packet_sha256"] == seed_packet_hash
    assert (header["width"], header["height"]) == (header["source_width"], header["source_height"]) == size
    assert (header["size"], header["rank"], header["projection_seed"], header["seed"], header["denoise_steps"]) == (32768, 1, 0, 42, 30)
    vector = np.load(folder / "reference.npy", allow_pickle=False)
    assert vector.dtype == np.dtype("<f4") and vector.shape == (32768,) and np.isfinite(vector).all()
    if decode is not None and not np.array_equal(decode(raw), vector):
        raise ValueError(f"Independent rANS re-decode mismatch: {folder}")
    adapter_header = dict(header)
    del adapter_header["offset"]
    adapter_header["scale"] = 1.0
    packed = json.dumps(adapter_header, ensure_ascii=False, allow_nan=False, sort_keys=True,
                        separators=(",", ":")).encode()
    adapter = struct.pack("<4sH", b"VU1\0", len(packed)) + packed + vector.tobytes()
    return raw, sha(vector.tobytes()), sha(signed(adapter)), training["selected_step"]


def check_row(root, key, row, size, content, legacy, old_root):
    source, tag, style = key
    raw, theta, adapter, step = content
    reused = source in REUSED and tag == "R020"
    assert legacy or row["reused"] == reused
    assert row["key"] == f"{source}-{tag}" and row["k"] == 32768 and row["selected_step"] == step
    assert (row["width"], row["height"]) == size
    path = root / row["image"]
    image = path.read_bytes()
    with Image.open(io.BytesIO(image)) as im:
        assert im.format == "PNG" and im.size == size
        im.verify()
    receipt_bytes = (root / row["receipt"]).read_bytes()
    receipt = json.loads(receipt_bytes)
    expected = dict(source_id=row["key"], style_id=style, output_size=list(size), seed=42, denoise_steps=30,
                    sigma=1, cfg=4, native_cfg=True, anchor_sha256=None, content_gain=1, style_gain=1,
                    content_sha256=adapter, style_sha256=row["style_sha256"], output_sha256=sha(image))
    assert all(receipt[field] == value for field, value in expected.items())
    assert receipt["output_sha256"] == row["image_sha256"] and sha(receipt_bytes) == row["receipt_sha256"]
    assert row["max_abs_error"] == 0 and row.get("receiver_exact", True)
    assert row.get("packet_format", row.get("container")) == "A3R3"
    assert row["content_frame_sha256"] == sha(raw) and row["theta_sha256"] == theta
    stream = root / row["stream"]
    warm = stream.read_bytes()
    cold = stream.with_name(stream.name.replace(".installed.bin", ".first-use.bin")).read_bytes()
    request = bytes([WIRE_IDS.index(style)])
    assert list(frames(warm)) == [(1, raw), (3, request)]
    cold_parts = list(frames(cold))
    assert len(cold_parts) == 3 and cold_parts[0] == (1, raw) and cold_parts[2] == (3, request)
    assert cold_parts[1][0] == 2 and sha(cold_parts[1][1]) == row["style_sha256"]
    assert sha(warm) == row["stream_sha256"] and len(warm) == row["installed_bytes"] == len(raw) + 11
    if reused and not legacy:
        folder = old_root / "header-ablation/r020"
        archived = folder / "out" / row["key"] / f"{style}.png"
        archived_wire = folder / "streams" / row["key"] / f"{style}.installed.bin"
        assert archived.read_bytes() == image and archived.with_suffix(".json").read_bytes() == receipt_bytes
        assert archived_wire.read_bytes() == warm
        original_fit = old_root / "header-ablation/fit" / row["key"] / "content.bin"
        assert original_fit.read_bytes() == raw
    assert len(warm) * 8 / 393216 == row.get("installed_bpp", row["bpp"]) == row["bpp"]
    assert len(cold) * 8 / 393216 == row["first_use_bpp"]
    if reused and not legacy:
        old = old_root / "header-ablation/r020/out" / row["key"] / path.name
        assert old.read_bytes() == image and old.with_suffix(".json").read_bytes() == receipt_bytes


def check_points(path, rows, allow_missing_v2):
    table = {}
    for row in csv.DictReader(path.open(encoding="utf-8-sig", newline="")):
        key = (row["source"], row["tag"], row["style"])
        if key in table:
            raise ValueError(f"Duplicate metric row {key}")
        table[key] = row
    if len(rows) == 960 and set(table) != set(rows):
        raise ValueError("Final points CSV must contain exactly the audited 960 keys")
    fields = (*METRICS, *(f"style_topiq_nr__{style}" for style in STYLES),
              *(f"style_topiq_fr_v2__{style}" for style in STYLES))
    optional = {metric for metric in fields if metric.startswith("style_topiq_fr_v2")} if allow_missing_v2 else set()
    for key, asset in rows.items():
        row = table[key]
        assert row["image_sha256"] == asset["image_sha256"], key
        assert row.get("packet_format", row.get("container")) == "A3R3", key
        assert row.get("receiver_exact", "").lower() in ("true", "1") and float(row["max_abs_error"]) == 0, key
        assert int(float(row["target_rank"])) in range(1, 23), key
        for field in ("first_use_bpp", "installed_bpp"):
            assert math.isclose(float(row[field]), asset.get(field, asset["bpp"]), rel_tol=0, abs_tol=1e-12)
        for metric in fields:
            if metric in optional and row.get(metric, "").strip() == "":
                continue
            if not math.isfinite(float(row[metric])):
                raise ValueError(f"Missing/nonfinite metric {metric} for {key}")
    return len(rows)


def montage(root, rows, source_dir, pairs, output, legacy):
    tags = ("R020",) if legacy else tuple(LIMITS)
    tile_width, tile_height = 234, 176
    stride = tile_height + 41
    gutter = 12
    canvas = Image.new("RGB", (gutter + (len(tags) + 1) * (tile_width + gutter),
                               51 + len(pairs) * stride), "#f7f6f1")
    draw = ImageDraw.Draw(canvas)
    heading = ImageFont.load_default(size=16)
    small = ImageFont.load_default(size=13)
    draw.text((gutter, 10), "Kodak24 | frozen A3R3 receiver" + (" | historical R020 smoke" if legacy else ""),
              fill="#17232b", font=heading)
    for col, label in enumerate(("Kodak source", *tags)):
        draw.text((gutter + col * (tile_width + gutter), 31), label, fill="#374754", font=small)
    for j, (source, style) in enumerate(pairs):
        y = 51 + j * stride
        original = source_dir / f"{source}.png"
        cells = [(original, f"{source} | {style.replace('_', ' ')}")]
        for tag in tags:
            row = rows[source, tag, style]
            cells.append((root / row["image"], f"{row['bpp']:.5f} bpp installed"))
        for i, (path, label) in enumerate(cells):
            x = gutter + i * (tile_width + gutter)
            draw.rectangle((x, y, x + tile_width - 1, y + tile_height - 1), fill="#dce4e9")
            with Image.open(path) as im:
                thumb = ImageOps.contain(im.convert("RGB"), (tile_width, tile_height), Image.Resampling.LANCZOS)
                canvas.paste(thumb, (x + (tile_width-thumb.width)//2, y + (tile_height-thumb.height)//2))
            draw.text((x, y + tile_height + 6), label, fill="#17232b", font=small)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=HERE / "assets")
    parser.add_argument("--originals", type=Path, default=ORIGINALS / "sources")
    parser.add_argument("--seeds", type=Path, default=ORIGINALS / "content")
    parser.add_argument("--code-root", type=Path, default=Path(os.environ.get("VAA_CODE_ROOT", REPO)),
                        help="Existing workspace providing style_condition.phase2_packet")
    parser.add_argument("--legacy-root", type=Path, default=HERE.parent / "new10-pipeline")
    parser.add_argument("--source", action="append", choices=SOURCES)
    parser.add_argument("--tag", action="append", choices=LIMITS)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--decode-rans", action="store_true")
    parser.add_argument("--rd-root", type=Path, default=Path(os.environ.get("A3_RD_ROOT", HERE.parent / "rd-k32768")))
    parser.add_argument("--points", type=Path)
    parser.add_argument("--allow-missing-v2", action="store_true")
    parser.add_argument("--sheet", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--legacy-smoke", action="store_true")
    args = parser.parse_args()
    root = args.legacy_root if args.legacy_smoke else args.assets
    sources = args.source or (sorted(REUSED) if args.legacy_smoke else SOURCES)
    tags = args.tag or (("R020",) if args.legacy_smoke else tuple(LIMITS))
    expected = keyset(sources, tags)
    all_rows = load_rows(root, args.legacy_smoke)
    if not args.source and not args.tag and not set(all_rows) <= expected:
        raise ValueError("Out-of-scope image rows")
    rows = {key: row for key, row in all_rows.items() if key in expected}
    if not rows or (args.require_complete and set(rows) != expected):
        raise ValueError(f"Found {len(rows)}/{len(expected)} receiver rows")
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(args.code_root))
    from style_condition.phase2_packet import read_packet
    hashes = json.loads((HERE / "input-sha256.json").read_bytes())
    decoder = legacy_decoder(args.rd_root) if args.decode_rans else None
    cache, dimensions, seed_hashes = {}, {}, {}
    for key, row in sorted(rows.items()):
        source, tag, _ = key
        if source not in dimensions:
            original = args.originals / f"{source}.png"
            seed = args.seeds / f"{source}.vup"
            assert sha(original.read_bytes()) == hashes[source]["png"] and sha(seed.read_bytes()) == hashes[source]["vup"]
            with Image.open(original) as im:
                dimensions[source] = im.size
            meta, theta, _ = read_packet(seed)
            assert dimensions[source] == (meta["width"], meta["height"]) in ((768, 512), (512, 768))
            assert (meta["bits"], meta["size"], meta["rank"], meta["projection_seed"]) == (8, 32768, 1, 0)
            seed_hashes[source] = sha(theta.astype("<f4").tobytes())
        if key[:2] not in cache:
            cache[key[:2]] = check_content(root, source, tag, dimensions[source], seed_hashes[source],
                                            hashes[source]["vup"], decoder, args.legacy_smoke)
        check_row(root, key, row, dimensions[source], cache[key[:2]], args.legacy_smoke, args.legacy_root)
    if args.sheet:
        pairs = (("kodim03", "Pop_Art"), ("kodim13", "Vector"), ("kodim23", "3D_Chibi"))
        if not args.legacy_smoke:
            portrait = next((s for s in SOURCES if dimensions.get(s) == (512, 768)), None)
            if portrait:
                pairs = (*pairs, (portrait, "Ghibli"))
        montage(root, rows, args.originals, pairs, args.sheet, args.legacy_smoke)
    count = Counter(key[1] for key in rows)
    receipt = dict(verified_images=len(rows), expected_images=len(expected), fit_packets=len(cache),
                   per_tag=dict(count), reused_rows=sum(key[0] in REUSED and key[1] == "R020" for key in rows),
                   independent_rans_decodes=len(cache) if decoder else 0,
                   frozen_receipt_exact_rows=len(rows),
                   metric_rows=check_points(args.points, rows, args.allow_missing_v2) if args.points else 0,
                   legacy_smoke=args.legacy_smoke)
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        temp = args.receipt.with_suffix(".tmp")
        temp.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        temp.replace(args.receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
