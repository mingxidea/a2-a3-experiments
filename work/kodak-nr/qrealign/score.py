"""Score Kodak24 receiver images and control sets with the official Q-ReAlign IQA rule."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import sys
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RECEIVER = ROOT / "results/omni22/kodak24-vaaf/receiver"
RESULTS = ROOT / "results/omni22/kodak24-nr"
LEVELS = ("excellent", "good", "fair", "poor", "bad")
WEIGHTS = (1.0, 0.75, 0.5, 0.25, 0.0)
FIELDS = ["relative_path", "score", "p1", "p2", "p3", "p4", "p5"]
SETS = {
    "kodak": (None, "qrealign.csv"),
    "controls": (HERE.parent / "controls.csv", "qrealign-controls.csv"),
    "calibration": (HERE.parent / "calibration.csv", "qrealign-calibration.csv"),
}


def input_paths(manifest):
    if manifest is None:
        return sorted(path.relative_to(ROOT).as_posix() for path in (RECEIVER / "decoded").glob("kodim*__*.png"))
    if manifest.is_file():
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            return list(dict.fromkeys(row["relative_path"] for row in csv.DictReader(stream)))
    return []


def read_scores(path):
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"Unexpected CSV columns in {path}")
        return {row["relative_path"]: [float(row[key]) for key in FIELDS[1:]] for row in reader}


def write_scores(destination, scores):
    staged = HERE / (destination.name + ".tmp")
    with staged.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        writer.writerows((path, *scores[path]) for path in sorted(scores))
    staged.replace(destination)


class Scorer:
    def __init__(self, device):
        from PIL import Image
        import torch
        import transformers
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.image = Image
        self.device = torch.device(device)
        print(f"Python {sys.version.split()[0]}, torch {torch.__version__}, Transformers {transformers.__version__}")
        if self.device.type == "cuda":
            print(f"CUDA device: {torch.cuda.get_device_name(self.device)}")
        checkpoint = HERE / "model"
        self.processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(checkpoint, dtype="auto", local_files_only=True)
        self.model = self.model.to(self.device).eval()
        messages = [{"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": "How would you rate the quality of this image?"},
        ]}]
        self.prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True) + "The quality of the image is"
        level_ids = [self.processor.tokenizer(" " + word, add_special_tokens=False).input_ids for word in LEVELS]
        if any(len(ids) != 1 for ids in level_ids):
            raise RuntimeError(f"Unexpected score tokenization: {level_ids}")
        self.token_ids = [ids[0] for ids in level_ids]
        self.weights = torch.tensor(WEIGHTS, device=self.device)
        print(f"Model {self.model.__class__.__name__}, dtype {self.model.dtype}, score token IDs {self.token_ids}")

    def _inputs(self, paths):
        images = []
        for path in paths:
            with self.image.open(ROOT / path) as image:
                images.append(image.convert("RGB"))
        return self.processor(text=[self.prompt] * len(images), images=images, return_tensors="pt").to(self.device)

    def reference_check(self, path):
        with self.torch.inference_mode():
            inputs = self._inputs([path])
            reference = self.model(**inputs).logits[:, -1, self.token_ids]
            last = self.model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, self.token_ids]
            difference = (reference.float() - last.float()).abs().max().item()
            print(f"Official full vs final-position max absolute logit difference: {difference}")
            if difference > 0.125:
                raise RuntimeError("Last-position inference does not match the official quick-start")

    def score(self, paths):
        with self.torch.inference_mode():
            inputs = self._inputs(paths)
            logits = self.model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, self.token_ids]
            probabilities = logits.softmax(-1)
            scores = (probabilities * self.weights).sum(-1).tolist()
            return [[score, *reversed(row)] for score, row in zip(scores, probabilities.tolist())]

    def groups(self, paths):
        groups = defaultdict(list)
        for path in paths:
            try:
                with self.image.open(ROOT / path) as image:
                    groups[image.size].append(path)
            except (FileNotFoundError, OSError) as error:
                print(f"Waiting for a readable image at {path}: {error}")
        return groups.values()


def expected_kodak_paths():
    protocol = json.loads((RECEIVER / "protocol.json").read_text(encoding="utf-8"))
    relative_receiver = (RECEIVER / "decoded").relative_to(ROOT).as_posix()
    styles = sorted({*protocol["styles"], "No_Style"})
    return {f"{relative_receiver}/{source}__{style}.png" for source in protocol["packet_sha256"] for style in styles}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--watch", action="store_true", help="Wait for all receiver images and both auxiliary manifests.")
    parser.add_argument("--set", choices=SETS, action="append", help="Output set to process, defaults to all three.")
    parser.add_argument("--reference-check", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    start_time = time.monotonic()
    if (HERE / "packages").is_dir():
        sys.path.insert(0, str(HERE / "packages"))
    selected = args.set or list(SETS)
    destinations = {name: RESULTS / SETS[name][1] for name in selected}
    scores = {name: read_scores(destinations[name]) for name in selected}
    expected = expected_kodak_paths() if "kodak" in selected else set()
    RESULTS.mkdir(parents=True, exist_ok=True)
    model = Scorer(args.device)
    reference_checked = not args.reference_check
    while True:
        finished = True
        for name in selected:
            manifest, _ = SETS[name]
            paths = input_paths(manifest)
            target_paths = expected if name == "kodak" else set(paths)
            existing = scores[name]
            unexpected = (set(paths) | set(existing)) - target_paths
            if unexpected:
                raise RuntimeError(f"Unexpected score input paths for {name}: {sorted(unexpected)}")
            pending = [path for path in paths if path not in existing]
            started = time.monotonic()
            previous_count = len(existing)
            for group in model.groups(pending):
                for offset in range(0, len(group), args.batch_size):
                    batch = group[offset : offset + args.batch_size]
                    if not reference_checked:
                        model.reference_check(batch[0])
                        reference_checked = True
                    try:
                        rows = model.score(batch)
                    except model.torch.cuda.OutOfMemoryError:
                        if len(batch) == 1:
                            raise
                        print("GPU memory was tight. Retrying these images one at a time.")
                        model.torch.cuda.empty_cache()
                        rows = None
                    if rows is None:
                        rows = [model.score([path])[0] for path in batch]
                    for path, row in zip(batch, rows):
                        if not all(math.isfinite(value) and 0 <= value <= 1 for value in row):
                            raise RuntimeError(f"Invalid Q-ReAlign outputs for {path}: {row}")
                        existing[path] = row
                    if len(existing) // 16 != (len(existing) - len(batch)) // 16:
                        write_scores(destinations[name], existing)
                        print(f"{name}: {len(existing)}/{len(target_paths)} scored")
            if len(existing) > previous_count:
                write_scores(destinations[name], existing)
                print(f"{name}: {len(existing)}/{len(target_paths)} scored, {len(existing) - previous_count} new in {time.monotonic() - started:.1f}s")
            finished &= bool(target_paths) and set(existing) == target_paths
        if finished or not args.watch:
            print(f"Finished after {time.monotonic() - start_time:.1f}s")
            return
        time.sleep(8)


if __name__ == "__main__":
    main()
