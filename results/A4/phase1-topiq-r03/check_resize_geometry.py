"""Compare both real 384px preprocessing paths on every pinned train/dev image."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import torch

from restore_assets import load_assets
from train_style_ablation import image_in_frame, read_rgb, target_frame


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "assets", "output"):
        p.add_argument("--"+key, required=True, type=Path)
    p.add_argument("--workers", default=8, type=int)
    args = p.parse_args()
    torch.set_num_threads(1)
    assets = load_assets(args.manifest)

    def compare(item):
        key, (_, _, names) = item
        source = read_rgb(args.assets / names[0])
        processed = []
        for geometry in ("square", "short-side"):
            frame = target_frame(source, 384, geometry)
            processed.append(image_in_frame(source, frame, geometry, (False,None)))
        return (key, source.size, torch.equal(*processed),
                hashlib.sha256(processed[0].contiguous().numpy().tobytes()).hexdigest())

    inventory = hashlib.sha256()
    sizes = Counter()
    differences = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for key, shape, same, pixel_sha in pool.map(compare, sorted(assets.items())):
            sizes[str(shape)] += 1
            if not same:
                differences.append(key)
            inventory.update(f"{key} {pixel_sha}\n".encode())
    report = {"unique_images":len(assets), "original_shapes":sizes, "pixel_mismatches":len(differences),
              "first_mismatches":differences[:10], "ordered_source_and_384_rgb_sha256":inventory.hexdigest(),
              "compared":"actual square and short-side 384 evaluation tensors before optional shared augmentation"}
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report), flush=True)


if __name__=="__main__":
    main()
