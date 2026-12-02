"""Score Route 1 strength sweep outputs as separate, paired Kodak variants."""

import json

import numpy as np
from skimage.metrics import structural_similarity

from .evaluate import BASE, metrics, pixels, sha, write_csv

from .route1 import SWEEP


def main():
    root = BASE / "out/route1"
    input_dir = BASE / "input"
    report = BASE / "report"
    manifest = json.loads((input_dir / "manifest.json").read_bytes())
    images, rows = {}, []
    for source in manifest["sources"]:
        stem = source["id"]
        original = input_dir / source["path"]
        source_hash = sha(original)
        if source_hash != source["sha256"]:
            raise ValueError(f"Source fingerprint mismatch: {original}")
        rgb = pixels(original)
        for style_row in manifest["styles"]:
            style = style_row["id"]
            for sigma, gain in SWEEP:
                stem_path = root / "sweep" / stem / style / f"sigma{sigma}-gain{gain}"
                output = stem_path.with_suffix(".png")
                if not output.is_file():
                    continue
                receipt = json.loads(stem_path.with_suffix(".json").read_bytes())
                fingerprint = sha(output)
                checks = dict(png_sha256=fingerprint, source_sha256=source_hash,
                              sigma=sigma, adapter_gain=gain, style=style,
                              bank_sha256=style_row["bank_sha256"],
                              packet_sha256=sha(stem_path.with_suffix(".vaw")))
                if any(receipt[key] != value for key, value in checks.items()):
                    raise ValueError(f"Sweep receipt mismatch: {output}")
                images[source_hash] = original
                images[fingerprint] = output
                ssim = structural_similarity(
                    rgb, pixels(output, (rgb.shape[1], rgb.shape[0])),
                    channel_axis=-1, data_range=255, gaussian_weights=True,
                    sigma=1.5, use_sample_covariance=False)
                rows.append(dict(source=stem, style=style, sigma=sigma, gain=gain,
                                 source_ssim=ssim, source_sha256=source_hash,
                                 png_sha256=fingerprint))
    if not rows:
        print("No sweep PNGs available to score", flush=True)
        return
    report.mkdir(parents=True, exist_ok=True)
    card, _, centers, _ = metrics.frozen_reference(
        metrics.WORK / "phase2-v2", metrics.PHASE2 / "model-v2")
    identity = metrics.features.encoder_identity()
    if identity != card["encoder_identity"]:
        raise ValueError("Frozen CSD encoder identity mismatch")
    names = card["raters"]
    device = metrics.features.device_name()
    encoded = metrics.embedding_cache(images, report / "sweep_csd_cache.npz", identity,
                                      "csd sweep", 768, device,
                                      lambda: metrics.features.encoders.load_encoder("csd", device), 0)
    scores = {key: np.clip(encoded[key] @ centers.T, -1, 1) for key in images}
    for row in rows:
        target = names.index(row["style"])
        values = scores[row["png_sha256"]]
        predicted = int(np.argmax(values))
        row.update(style_cosine=float(values[target]),
                   style_delta=float(values[target] - scores[row["source_sha256"]][target]),
                   predicted_style=names[predicted], target_top1=int(predicted == target))
    write_csv(report / "route1_sweep.csv", rows)
    print(f"Scored {len(rows)} sweep outputs", flush=True)


if __name__ == "__main__":
    main()
