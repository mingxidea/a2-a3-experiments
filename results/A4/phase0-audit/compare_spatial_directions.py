"""Check the archived models' within-source, within-style ordering against each frozen DINOv2 proxy."""
import argparse
import json
from pathlib import Path

from shortcut_audit import (SCORES_SHA, SHAPE, SourceBootstrap, atomic_json, grid, load_scores,
                            numeric, rate_analysis, read_csv)


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--spatial", type=Path, default=here / "dino_spatial_eight_rates.csv")
    parser.add_argument("--receipt", type=Path, default=here / "dino_spatial_receipt.json")
    parser.add_argument("--output", type=Path, default=here / "spatial_proxy_agreement.json")
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_bytes())
    digest = receipt["outputs_sha256"][args.spatial.name]
    measured = grid(read_csv(args.spatial, digest))
    base, _, bits, _, style, content = load_scores(args.inventory, None, None)
    for old, new in zip(base, measured, strict=True):
        if any(old[k] != new[k] for k in ("id", "image_sha256", "reference_sha256")):
            raise ValueError(f"Mismatched Kodak output at {old['id']}")
    boot = SourceBootstrap(10000, 20261120)
    results = {}
    for proxy in ("dino_cls", "dino_patch4x4_mean", "dino_patch_p20", "dino_mix"):
        features = numeric(measured, [proxy], SHAPE, -1, 1)
        full, _ = rate_analysis(style, content, bits, features, boot)
        results[proxy] = {k:full[k] for k in ("pairs", "eligible", "metrics", "paired_differences")}
    atomic_json(args.output, dict(kodak_inventory_sha256=SCORES_SHA, dino_output_sha256=digest,
                                  bootstrap_sources=24, resamples=10000, seed=20261120, results=results))


if __name__ == "__main__":
    main()
