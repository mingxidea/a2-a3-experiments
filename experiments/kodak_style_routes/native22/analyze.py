"""Verify receiver evidence, measure bytes from disk and score the new native-CFG outputs."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from .wire import SOURCES, STYLES, unpack

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/kodak-dual-native-22"
INPUT = ROOT / "experiments/kodak_style_routes/full24/input"
PIXELS = 768 * 512


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def verify():
    from style_condition.phase2_packet import read_packet

    assert (OUT / "native.exit").read_text().strip() == "0"
    manifest = json.loads((OUT / "received/manifest.json").read_bytes())
    prompts = json.loads((OUT / "received/style_prompts.json").read_bytes())
    assert {r["id"] for r in manifest["sources"]} == set(SOURCES)
    assert all("path" not in r for r in manifest["sources"])
    assert set(prompts) == {r["id"] for r in manifest["styles"]} == set(STYLES)
    rates = read_csv(OUT / "rates.csv")
    assert len(rates) == len(SOURCES) * len(STYLES)
    by_key = {(r["source"], r["style"]): r for r in rates}
    code_hash = sha((OUT / "receiver.py").read_bytes())
    sessions = []
    for source in SOURCES:
        content_path = INPUT / "content" / f"{source}.vup"
        content = content_path.read_bytes()
        caption = next(r["caption"] for r in manifest["sources"] if r["id"] == source)
        header, _, _ = read_packet(content_path)
        width, height = header["source_width"], header["source_height"]
        assert width * height == PIXELS
        assert (header["bits"], header["size"], header["rank"], header["caption"]) == (8, 32768, 1, caption)
        folder = OUT / "streams" / source
        requests, vectors = [], []
        for i, style in enumerate(STYLES):
            row = by_key[source, style]
            vector_path = INPUT / "bank" / f"{style}.vup"
            vector = vector_path.read_bytes()
            style_header, _, _ = read_packet(vector_path)
            assert (style_header["bits"], style_header["size"], style_header["rank"]) == (8, 4096, 4)
            request = (3, bytes([i]))
            vectors.append((2, vector))
            requests.append(request)
            for suffix, prefix, frames in [
                ("installed", "installed", [(1, content), request]),
                ("first-use", "first_use", [(1, content), (2, vector), request]),
            ]:
                path = folder / f"{style}.{suffix}.bin"
                size = path.stat().st_size
                assert list(unpack(path)) == frames and size == int(row[prefix + "_bytes"])
                assert math.isclose(size * 8 / PIXELS, float(row[prefix + "_bpp"]))
            assert (len(content), len(vector), 6) == tuple(int(row[k]) for k in
                    ("content_vup_bytes", "style_vup_bytes", "request_bytes"))
            png = OUT / "outputs" / source / f"{style}.png"
            receipt = json.loads(png.with_suffix(".json").read_bytes())
            expected = dict(source_id=source, style_id=style, arm="both", sigma=1, cfg=4,
                            denoise_steps=30, seed=42, native_cfg=True, anchor_sha256=None,
                            content_gain=1, style_gain=1, layers=240, width=width, height=height,
                            output_size=[width, height], positive_prompt=f"{prompts[style]} {caption}",
                            negative_prompt="", content_sha256=sha(content), style_sha256=sha(vector),
                            code_sha256=code_hash, output_sha256=sha(png.read_bytes()))
            assert all(receipt[k] == v for k, v in expected.items()), png
            with ZipFile(png.with_suffix(".zip")) as archive:
                assert sorted(archive.namelist()) == ["content.vup", "generation.json", "style.vup"]
                assert json.loads(archive.read("generation.json")) == receipt
                assert archive.read("content.vup") == content and archive.read("style.vup") == vector
            with Image.open(png) as im:
                assert im.size == (width, height) and im.format == "PNG"
                im.verify()
            row["output_sha256"] = receipt["output_sha256"]
        session = dict(source=source, content_bytes=len(content), request_bytes=6,
                       installed_single_bpp=float(by_key[source, STYLES[0]]["installed_bpp"]))
        for suffix, prefix, frames in [
            ("installed", "installed", [(1, content)] + requests),
            ("first-use", "first_use", [(1, content)] + vectors + requests),
        ]:
            path = folder / f"all22.{suffix}.bin"
            assert list(unpack(path)) == frames
            size = path.stat().st_size
            session[prefix + "_22_bytes"] = size
            session[prefix + "_22_bpp_per_source"] = size * 8 / PIXELS
            session[prefix + "_22_bpp_per_output"] = size * 8 / (PIXELS * len(STYLES))
        sessions.append(session)
    assert len({r["output_sha256"] for r in rates}) == len(rates)
    write_csv("sessions.csv", sessions)
    batch_rates = []
    for mode in ("installed", "first-use"):
        parts = [OUT / "streams" / source / f"all22.{mode if i == 0 else 'installed'}.bin"
                 for i, source in enumerate(SOURCES)]
        prefix = "three-sources" if len(SOURCES) == 3 else "kodak24"
        stream = OUT / "streams" / f"{prefix}.{mode}.bin"
        stream.write_bytes(b"".join(p.read_bytes() for p in parts))
        records = list(unpack(stream))
        assert records == [field for p in parts for field in unpack(p)]
        assert [kind for kind, _ in records].count(1) == len(SOURCES)
        assert [kind for kind, _ in records].count(2) == (0 if mode == "installed" else len(STYLES))
        assert [kind for kind, _ in records].count(3) == len(rates)
        size = stream.stat().st_size
        batch_rates.append(dict(starting_bank=mode, sources=len(SOURCES), outputs=len(rates),
                                bytes=size, bpp_per_output_pixel=size * 8 / (PIXELS * len(rates))))
    write_csv("batch-rates.csv", batch_rates)
    first = OUT / "outputs/kodim23/Pixel.png"
    repeat = OUT / "warm-output/kodim23/Pixel.png"
    if repeat.exists():
        reference = json.loads(first.with_suffix(".json").read_bytes())
        replay = json.loads(repeat.with_suffix(".json").read_bytes())
        assert replay == reference
        assert first.read_bytes() == repeat.read_bytes() and (OUT / "warm.exit").read_text().strip() == "0"
        verification = dict(verified_images=len(rates), matched_single_request_streams=2 * len(rates),
                            matched_22_style_streams=2 * len(SOURCES), matched_batch_streams=len(batch_rates),
                            matched_generation_receipts=len(rates), anchor_free_receipts=len(rates),
                            replay="kodim23 / Pixel", installed_stream_png_sha256=sha(repeat.read_bytes()),
                            first_use_stream_png_sha256=sha(first.read_bytes()), png_bytes_identical=True)
        (OUT / "verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    return rates


def score(method):
    from experiments.codec_demo.evaluate import pixels, scorer
    import numpy as np
    from style_condition.encoders import load_encoder
    import torch

    images = sorted((OUT / "outputs").glob("kodim*/*.png"))
    assert images
    cache = OUT / f"{method}.json"
    values = json.loads(cache.read_bytes()) if cache.exists() else {}
    digests = {p: sha(p.read_bytes()) for p in images}
    images = [p for p in images if digests[p] not in values]
    if not images:
        print(method, len(values), flush=True)
        return
    if method == "csd":
        model = load_encoder("csd", "cuda" if torch.cuda.is_available() else "cpu")
        with np.load(ROOT / "results/codec-demo/centers.npz") as centers:
            mat = np.stack([centers[s] for s in STYLES])
        assert np.allclose(np.linalg.norm(mat, axis=1), 1)
        def sims(paths):
            batch = []
            for path in paths:
                with Image.open(path) as im:
                    batch.append(im.convert("RGB"))
            return model(batch) @ mat.T
        raw = {}
        for i in range(0, len(SOURCES), 4):
            batch = SOURCES[i:i + 4]
            raw.update(zip(batch, sims([INPUT / "sources" / f"{s}.png" for s in batch])))
        for i in range(0, len(images), 4):
            paths = images[i:i + 4]
            for path, sim in zip(paths, sims(paths)):
                target = STYLES.index(path.stem)
                values[digests[path]] = dict(
                    csd=float(sim[target]), raw_csd=float(raw[path.parent.name][target]),
                    csd_gain=float(sim[target] - raw[path.parent.name][target]),
                    predicted_style=STYLES[int(sim.argmax())], target_rank=int((sim > sim[target]).sum()) + 1)
    else:
        run = scorer(method) if method != "fr" else None
        for path in images:
            ref = INPUT / "sources" / f"{path.parent.name}.png"
            measures = run(path) if run else pixels(dict(image=path, reference=ref, group="Kodak"))
            assert all(math.isfinite(float(v)) for v in measures.values())
            values[digests[path]] = measures
    temp = cache.with_suffix(".tmp")
    temp.write_text(json.dumps(values), encoding="utf-8")
    temp.replace(cache)
    print(method, len(values), flush=True)


def main():
    global OUT, SOURCES
    parser = argparse.ArgumentParser()
    parser.add_argument("--a2", action="store_true")
    parser.add_argument("mode", choices=("verify", "combine", "fr", "liqe", "qualiclip", "qrealign", "csd"))
    args = parser.parse_args()
    mode = args.mode
    if args.a2:
        OUT = ROOT / "results/A2"
        SOURCES = tuple(f"kodim{i:02}" for i in range(1, 25))
    if mode not in ("verify", "combine"):
        score(mode)
        return
    rows = verify()
    if mode == "combine":
        for method in ("fr", "liqe", "qualiclip", "qrealign", "csd"):
            scores = json.loads((OUT / f"{method}.json").read_bytes())
            assert set(scores) == {r["output_sha256"] for r in rows}
            for row in rows:
                row.update(scores[row["output_sha256"]])
        write_csv("per-image.csv", rows)
    print("Verified", len(rows), "images and receipts,", 2*(len(rows)+len(SOURCES)+1), "application streams", flush=True)


if __name__ == "__main__":
    main()
