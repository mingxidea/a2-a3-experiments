"""Score the Kodak24 codec supplement with the frozen Linux A5 official CPU workers."""
import argparse
import csv
from importlib.metadata import version
import json
import os
from pathlib import Path

EXPECTED = {"transformers": "4.37.2", "numpy": "2.2.6", "Pillow": "12.1.1",
            "pyiqa": "0.1.13", "timm": "1.0.31"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("cloud_paths.json"))
    parser.add_argument("--assets", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    actual = {package: version(package) for package in EXPECTED}
    if actual != EXPECTED:
        raise ValueError(f"Package versions differ from locked environment: {actual}")
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_TF="0")
    from a5_runtime import setup, check, save, sha
    from predict_decoupled_a5 import quality
    assets = args.assets.resolve(strict=True)
    manifest = assets / "inputs.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 504 or len({row["image_sha256"] for row in rows}) != 504:
        raise ValueError("Expected 504 unique decoded image hashes")
    inventory = []
    for row in rows:
        image_hash = row["image_sha256"]
        image = (assets / "images" / f"{image_hash}.png").resolve(strict=True)
        if not image.is_relative_to(assets / "images"):
            raise ValueError("Image path leaves the input directory")
        check(image, image_hash)
        # A3 inventory validates two paths even for a no-reference metric.
        # This alias is never read by the TOPIQ-NR or LIQE scoring functions.
        inventory.append(dict(id=row["id"], style="", image=str(image), image_sha256=image_hash,
                              reference=str(image), reference_sha256=image_hash))
    settings = setup(args.config, "cpu")
    workers = quality(inventory, rows, settings)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, rows)
    receipt = dict(rows=len(rows), separate_cpu_pids=True, packages=actual, torch=version("torch"),
                   inputs_sha256=sha(manifest), config_sha256=sha(args.config),
                   output_sha256=sha(args.output), workers=workers)
    args.output.with_suffix(".receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
