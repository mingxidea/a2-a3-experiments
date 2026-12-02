"""Run the original QualiCLIP checkpoint on Kodak24 and sensitivity controls."""

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from functools import partial
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import Normalize, ToTensor


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
UPSTREAM = HERE / "upstream" / "QualiCLIP-0839edd7ba02f7ec6ae4e7ac8bfaca625bca2a2e"
CHECKPOINTS = HERE / "checkpoints"
WEIGHTS = {
    "qualiclip.pth": "5818e085ac4b3d297cdd183fd2b1d8a4ddb2242e5bb7fd24b2cd66d7d132bc7e",
    "RN50.pt": "afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762",
}
RECEIVER = ROOT / "results/omni22/kodak24-vaaf/receiver"
CONTROLS = HERE.parent / "controls.csv"
RESULTS = ROOT / "results/omni22/kodak24-nr"
STYLE_REGISTRY = ROOT / "work/omni22/kodak24-vaaf/inputs/styles.json"
NORMALIZE = Normalize(
    mean=[0.48145466, 0.4578275, 0.40821073],
    std=[0.26862954, 0.26130258, 0.27577711],
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_model(device):
    for filename, expected in WEIGHTS.items():
        path = CHECKPOINTS / filename
        if digest(path) != expected:
            raise ValueError(f"Unexpected checkpoint hash: {path}")
    sys.path[:0] = [str(UPSTREAM), str(HERE / "deps")]
    from clip import clip

    # Keep both checkpoint caches local while using the unchanged upstream model.
    clip.load = partial(clip.load, device="cpu", download_root=str(CHECKPOINTS))
    torch.hub.set_dir(str(HERE))
    return torch.hub.load(str(UPSTREAM), "QualiCLIP", source="local").eval().to(device)


def expected_receiver_paths():
    styles = set(json.loads(STYLE_REGISTRY.read_text(encoding="utf-8")))
    styles.add("No_Style")
    if len(styles) != 23:
        raise ValueError(f"Expected 22 styles plus neutral, found {len(styles)}")
    return [
        RECEIVER / "decoded" / f"kodim{source:02d}__{style}.png"
        for source in range(1, 25)
        for style in sorted(styles)
    ]


def expected_control_paths():
    if not CONTROLS.is_file():
        return []
    with CONTROLS.open(encoding="utf-8-sig", newline="") as stream:
        return [ROOT / row["relative_path"] for row in csv.DictReader(stream)]


def available_images(paths, receiver):
    for path in paths:
        if not path.is_file():
            continue
        if receiver:
            record_path = RECEIVER / "records" / f"{path.stem}.json"
            if not record_path.is_file():
                continue
            record = json.loads(record_path.read_text(encoding="utf-8"))
            if record["status"] != "decoded" or record["png"] != f"decoded/{path.name}":
                raise ValueError(f"Unexpected decode record: {record_path}")
        sha256 = digest(path)
        if receiver and sha256 != record["png_sha256"]:
            raise ValueError(f"Receiver image hash differs from decode record: {path}")
        yield path, sha256


def score_images(images, cache, model, device, batch_size):
    by_size = defaultdict(list)
    for path, sha256 in images:
        relative = path.relative_to(ROOT).as_posix()
        if relative in cache and cache[relative]["sha256"] == sha256:
            continue
        with Image.open(path) as image:
            by_size[image.size].append((path, relative, sha256))
    to_tensor = ToTensor()
    with torch.inference_mode():
        for jobs in by_size.values():
            for offset in range(0, len(jobs), batch_size):
                batch = jobs[offset : offset + batch_size]
                tensors = []
                for path, _, _ in batch:
                    with Image.open(path) as image:
                        tensors.append(NORMALIZE(to_tensor(image.convert("RGB"))))
                pixels = torch.stack(tensors).to(device)
                with torch.amp.autocast(device.type, enabled=device.type == "cuda"):
                    scores = model(pixels).tolist()
                for (_, relative, sha256), score in zip(batch, scores, strict=True):
                    if not math.isfinite(score) or not 0 <= score <= 1:
                        raise ValueError(f"Unexpected QualiCLIP score {score}: {relative}")
                    cache[relative] = {"sha256": sha256, "score": score}


def write_scores(filename, images, cache):
    temporary = HERE / f"{filename}.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["relative_path", "score"])
        for path, _ in images:
            relative = path.relative_to(ROOT).as_posix()
            writer.writerow([relative, cache[relative]["score"]])
    temporary.replace(RESULTS / filename)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--watch", action="store_true", help="Wait for all verified receiver images and controls")
    parser.add_argument("--poll-seconds", type=float, default=25)
    args = parser.parse_args()
    if args.batch_size < 1 or args.poll_seconds <= 0:
        parser.error("batch size and poll interval must be positive")
    device = torch.device(args.device)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    RESULTS.mkdir(parents=True, exist_ok=True)
    cache_path = HERE / f"scores-{device.type}-b{args.batch_size}.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}
    expected = expected_receiver_paths()
    print(f"QualiCLIP on {device}, batch {args.batch_size}, cached images: {len(cache)}", flush=True)
    model = None
    while True:
        controls = expected_control_paths()
        received = list(available_images(expected, receiver=True))
        control_images = list(available_images(controls, receiver=False))
        images = received + control_images
        needs_scores = any(
            cache.get(path.relative_to(ROOT).as_posix(), {}).get("sha256") != sha256
            for path, sha256 in images
        )
        if needs_scores:
            if model is None:
                model = load_model(device)
            score_images(images, cache, model, device, args.batch_size)
            temporary = cache_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(cache, indent=2), encoding="utf-8")
            temporary.replace(cache_path)
        if received:
            write_scores("qualiclip.csv", received, cache)
        if control_images:
            write_scores("qualiclip-controls.csv", control_images, cache)
        print(
            f"receiver {len(received)}/{len(expected)}, controls {len(control_images)}/{len(controls)}",
            flush=True,
        )
        if not args.watch or (len(received) == len(expected) and controls and len(control_images) == len(controls)):
            break
        if model is not None and device.type == "cuda":
            model = None
            torch.cuda.empty_cache()
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
