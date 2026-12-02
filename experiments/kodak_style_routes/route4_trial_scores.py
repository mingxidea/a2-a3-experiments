"""Score the route 4 pilot and matched control arms against the frozen style centers."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

from evaluate import metrics, pixels, sha, structural_similarity

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--input", type=Path, default=HERE / "input")
    parser.add_argument("--paired-content", action="store_true", help="Score the full grid against the matched content-only arms")
    parser.add_argument("--ssim-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((args.input / "manifest.json").read_bytes())
    sources = {row["id"]: args.input / row["path"] for row in manifest["sources"]}
    images = {sha(p): p for p in sources.values()}
    rows = []
    if args.paired_content:
        output_paths = [*args.root.glob("kodim*/*.png"),
                        *(args.root / "controls").glob("kodim*/*/content_only.png")]
    else:
        output_paths = args.root.rglob("*.png")
    for p in sorted(output_paths):
        receipt = json.loads(p.with_suffix(".json").read_bytes())
        fingerprint = sha(p)
        if fingerprint != receipt["output_sha256"]:
            raise ValueError(f"PNG checksum differs from the receipt for {p}")
        source = sources[receipt["source_id"]]
        source_pixels = pixels(source)
        height, width = source_pixels.shape[:2]
        score = structural_similarity(source_pixels, pixels(p, (width, height)),
                                      channel_axis=-1, data_range=255, gaussian_weights=True,
                                      sigma=1.5, use_sample_covariance=False)
        images[fingerprint] = p
        rows.append({**{key: receipt[key] for key in ("source_id", "style_id", "arm", "sigma",
                     "sampler", "content_gain", "style_gain", "seed", "denoise_steps", "cfg",
                     "anchor_sha256", "content_sha256", "style_sha256")},
                     "positive_prompt": receipt.get("positive_prompt", receipt["caption"]),
                     "ssim": float(score), "sha256": fingerprint, "source_sha256": sha(source),
                     "image": p.relative_to(args.root).as_posix()})
    if not rows:
        raise ValueError(f"No route 4 trial images in {args.root}")
    if not args.ssim_only:
        card, _, centers, _ = metrics.frozen_reference(metrics.WORK / "phase2-v2", metrics.PHASE2 / "model-v2")
        identity = metrics.features.encoder_identity()
        if identity != card["encoder_identity"]:
            raise ValueError("Frozen CSD encoder identity mismatch")
        device = metrics.features.device_name()
        encoded = metrics.embedding_cache(images, args.root / "csd_cache.npz", identity, "csd", 768,
                                          device, lambda: metrics.features.encoders.load_encoder("csd", device), 0)
        for row in rows:
            i = card["raters"].index(row["style_id"])
            center = centers[i]
            row["csd"] = float(np.clip(encoded[row["sha256"]] @ center, -1, 1))
            neutral = float(np.clip(encoded[row["source_sha256"]] @ center, -1, 1))
            row["csd_delta"] = row["csd"] - neutral
    write_csv(args.root / ("paired_arms_scores.csv" if args.paired_content else "trial_scores.csv"), rows)
    if args.paired_content:
        summarize_pairs(args.root, rows, manifest, args.ssim_only)
    groups = defaultdict(list)
    for row in rows:
        gain_folder = next((x for x in Path(row["image"]).parts if x.startswith("style-gain-")), "")
        groups[(row["sigma"], gain_folder, row["arm"])].append(row)
    for (sigma, gain_folder, arm), group in sorted(groups.items()):
        fields = ("ssim",) if args.ssim_only else ("ssim", "csd", "csd_delta")
        print(sigma, gain_folder, arm, len(group), {key: round(mean(r[key] for r in group), 5) for key in fields})


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_pairs(root, rows, manifest, ssim_only):
    expected_pairs = {(s["id"], t["id"]) for s in manifest["sources"] for t in manifest["styles"]}
    indexed = {(row["source_id"], row["style_id"], row["arm"]): row for row in rows}
    expected_keys = {(s, t, arm) for s, t in expected_pairs for arm in ("both", "content_only")}
    if indexed.keys() != expected_keys or len(indexed) != len(rows):
        raise ValueError(f"Incomplete paired grid: {len(indexed)}/{len(expected_keys)} unique arms")
    pairs = []
    for source, style in sorted(expected_pairs):
        both = indexed[source, style, "both"]
        control = indexed[source, style, "content_only"]
        keys = ("sigma", "sampler", "content_gain", "seed", "denoise_steps", "cfg",
                "anchor_sha256", "content_sha256", "style_sha256", "positive_prompt")
        if any(both[k] != control[k] for k in keys) or control["style_gain"] != 0 or both["style_gain"] <= 0:
            raise ValueError(f"Unmatched content-only control for {source}/{style}")
        pairs.append(dict(source=source, style=style, style_gain=both["style_gain"],
                          both_ssim=both["ssim"], content_only_ssim=control["ssim"],
                          delta_ssim=both["ssim"] - control["ssim"],
                          **({} if ssim_only else dict(both_csd=both["csd"], content_only_csd=control["csd"],
                                                     delta_csd=both["csd"] - control["csd"]))))
    write_csv(root / "style_lora_paired.csv", pairs)
    fields = ("delta_ssim",) if ssim_only else ("delta_csd", "delta_ssim")

    def summarize(label, group):
        return dict(style=label, count=len(group),
                    **{f"mean_{f}": mean(r[f] for r in group) for f in fields},
                    **{f"positive_{f}_count": sum(r[f] > 0 for r in group) for f in fields})

    overall = summarize("all", pairs)
    by_style = [summarize(t["id"], [r for r in pairs if r["style"] == t["id"]])
                for t in manifest["styles"]]
    by_style.sort(key=lambda row: (-row[f"mean_{fields[0]}"], row["style"]))
    write_csv(root / "style_lora_ranked.csv", [overall, *by_style])
    print("Style LoRA contribution (both minus matched content only):", overall)


if __name__ == "__main__":
    main()
