"""Verify and compare the matched Kodak route 3 optimization pilots."""
from hashlib import sha256
import json
from statistics import mean

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from skimage.metrics import structural_similarity

from .evaluate import BASE, metrics, pixels, sha, write_csv

SCENE = "kodim03"
STYLES = ("Pop_Art", "Chinese_Ink", "Pixel")
LABELS = {
    "strict12": "Strict / 12 updates",
    "semantic12": "Semantic / 12 updates",
    "strict48": "Strict / 48 updates",
}


def main():
    report = BASE / "report"
    source = BASE / "input/sources/kodim03.png"
    source_hash = sha(source)
    source_rgb = pixels(source)
    roots = {
        "strict12": BASE / "out/route3",
        "semantic12": BASE / "out/route3_semantic",
        "strict48": BASE / "out/route3/long48",
    }
    images = {source_hash: source}
    paths = {}
    rows = []
    for variant, folder in roots.items():
        if not (folder / "receiver.json").is_file():
            continue
        receiver = json.loads((folder / "receiver.json").read_bytes())
        for style in STYLES:
            packet = folder / SCENE / f"{style}.vup"
            image = packet.with_suffix(".png")
            sender = json.loads(packet.with_suffix(".json").read_bytes())
            received = receiver[f"{SCENE}/{style}.vup"]
            rgb_hash = sha256(pixels(image).tobytes()).hexdigest()
            if (sha(packet) != received["packet_sha256"]
                    or sender["packet_sha256"] != received["packet_sha256"]
                    or sha(image) != received["png_sha256"]
                    or rgb_hash != sender["selected"]["rgb_sha256"] or rgb_hash != received["rgb_sha256"]
                    or packet.stat().st_size != received["bytes"] or not received["sender_rgb_match"]):
                raise ValueError(f"Receipt mismatch: {image}")
            image_hash = received["png_sha256"]
            images[image_hash] = image
            paths[variant, style] = image
            ssim = structural_similarity(
                source_rgb, pixels(image, (source_rgb.shape[1], source_rgb.shape[0])),
                channel_axis=-1, data_range=255, gaussian_weights=True,
                sigma=1.5, use_sample_covariance=False)
            rows.append(dict(variant=variant, source=SCENE, style=style, source_ssim=ssim,
                             selected_step=sender["selected"]["step"], png_sha256=image_hash,
                             rgb_sha256=rgb_hash, packet_sha256=received["packet_sha256"],
                             packet_bytes=received["bytes"]))
    card, _, centers, _ = metrics.frozen_reference(
        metrics.WORK / "phase2-v2", metrics.PHASE2 / "model-v2")
    identity = metrics.features.encoder_identity()
    if identity != card["encoder_identity"]:
        raise ValueError("Frozen CSD encoder identity mismatch")
    names = card["raters"]
    device = metrics.features.device_name()
    embeddings = metrics.embedding_cache(
        images, report / "route3_pilot_csd_cache.npz", identity, "CSD route3 pilot", 768,
        device, lambda: metrics.features.encoders.load_encoder("csd", device), 0)
    scores = {key: np.clip(embedding @ centers.T, -1, 1) for key, embedding in embeddings.items()}
    for row in rows:
        target = names.index(row["style"])
        values = scores[row["png_sha256"]]
        predicted = int(np.argmax(values))
        row.update(style_cosine=float(values[target]),
                   style_delta=float(values[target] - scores[source_hash][target]),
                   target_top1=int(target == predicted), predicted_style=names[predicted])
    baseline = {row["style"]: row for row in rows if row["variant"] == "strict12"}
    for row in rows:
        match = baseline[row["style"]]
        row.update(ssim_vs_strict12=row["source_ssim"] - match["source_ssim"],
                   cosine_vs_strict12=row["style_cosine"] - match["style_cosine"])
    write_csv(report / "route3_pilot.csv", rows)
    variants = [variant for variant in roots if (variant, STYLES[0]) in paths]
    canvas = Image.new("RGB", (340 * (len(variants) + 1), 716), "#171a21")
    draw = ImageDraw.Draw(canvas)
    for col, label in enumerate(("Original", *(LABELS[v] for v in variants))):
        draw.text((col * 340 + 10, 8), label, fill="white")
    for i, style in enumerate(STYLES):
        for col, path in enumerate((source, *(paths[v, style] for v in variants))):
            with Image.open(path) as picture:
                tile = ImageOps.contain(picture.convert("RGB"), (320, 214))
            canvas.paste(tile, (col * 340 + 10, 26 + 230 * i))
        draw.text((10, 240 + 230 * i), style, fill="white")
    canvas.save(report / "route3_pilot.png")
    for variant in variants:
        subset = [row for row in rows if row["variant"] == variant]
        print(variant, len(subset), {key: mean(row[key] for row in subset) for key in
              ("source_ssim", "style_cosine", "style_delta", "target_top1")}, flush=True)


if __name__ == "__main__":
    main()
