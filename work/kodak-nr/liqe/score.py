"""Score Kodak24 receiver PNGs and distortion controls with pretrained LIQE."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RECEIVER = ROOT / "results/omni22/kodak24-vaaf/receiver"
CONTROLS = HERE.parent / "controls.csv"
OUTPUT = ROOT / "results/omni22/kodak24-nr"
WEIGHTS = HERE / "weights/liqe_koniq.pt"
FIELDS = ("relative_path", "score")


def read_existing(path):
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as stream:
        return {row["relative_path"]: float(row["score"]) for row in csv.DictReader(stream)}


def write_scores(path, scores):
    staged = path.with_suffix(f".csv.{os.getpid()}.tmp")
    with staged.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        writer.writerows(sorted(scores.items()))
    staged.replace(path)


def receiver_images():
    with (RECEIVER / "protocol.json").open(encoding="utf-8") as stream:
        protocol = json.load(stream)
    styles = sorted({*protocol["styles"], "No_Style"})
    paths = [RECEIVER / "decoded" / f"{source}__{style}.png"
             for source in sorted(protocol["packet_sha256"]) for style in styles]
    completed = [path for path in paths if path.is_file()
                 and (RECEIVER / "records" / f"{path.stem}.json").is_file()]
    return completed, len(paths)


def control_images():
    if not CONTROLS.is_file():
        return [], None
    with CONTROLS.open(newline="", encoding="utf-8-sig") as stream:
        paths = [ROOT / row["relative_path"] for row in csv.DictReader(stream)]
    return [path for path in paths if path.is_file()], len(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()

    sys.path.insert(0, str(HERE / "vendor"))
    os.environ["TORCH_HOME"] = str(HERE / "torch")
    os.environ.setdefault("USE_TF", "0")
    (HERE / "torch/hub/pyiqa").mkdir(parents=True, exist_ok=True)
    import torch
    import pyiqa

    torch.set_num_threads(2)
    print(f"PyIQA {pyiqa.__version__}, PyTorch {torch.__version__}, device {args.device}", flush=True)
    with torch.no_grad():
        metric = pyiqa.create_metric("liqe", device=args.device, pretrained_model_path=str(WEIGHTS))

    OUTPUT.mkdir(parents=True, exist_ok=True)
    groups = [(OUTPUT / "liqe.csv", receiver_images), (OUTPUT / "liqe-controls.csv", control_images)]
    histories = {destination: read_existing(destination) for destination, _ in groups}
    while True:
        completed = True
        for destination, list_images in groups:
            paths, expected = list_images()
            scores = histories[destination]
            scored = 0
            for path in paths:
                relative = path.relative_to(ROOT).as_posix()
                if relative in scores:
                    continue
                score = metric(str(path)).item()
                if not math.isfinite(score) or not 1 <= score <= 5:
                    raise ValueError(f"Unexpected LIQE score for {relative}: {score}")
                scores[relative] = score
                scored += 1
                if scored % 8 == 0:
                    write_scores(destination, scores)
                    print(f"{destination.name} {len(scores)}/{expected}", flush=True)
            if scored % 8:
                write_scores(destination, scores)
                print(f"{destination.name} {len(scores)}/{expected}", flush=True)
            completed &= expected is not None and len(paths) == expected and len(scores) == expected
        if completed or not args.watch:
            break
        time.sleep(45)


if __name__ == "__main__":
    main()
