"""Replay four archived Kodak streams through the current generator and compare pixels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from run import load_original


CONTROLS = (("kodim01", "R020", "Vector"), ("kodim06", "R055", "Line"),
            ("kodim13", "R120", "Oil_Painting"), ("kodim24", "R160", "Ghibli"))
INVENTORY_SHA = "26b99165b857304656bd23acadfa972c92dce2f4bac59248355172703bfca702"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("kodak-root", "inventory", "work"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    archived = args.kodak_root.resolve(strict=True)
    work = args.work.resolve()
    if work == archived or archived in work.parents or work in archived.parents:
        parser.error("Use a separate directory for the replays")
    raw = args.inventory.read_bytes()
    if hashlib.sha256(raw).hexdigest() != INVENTORY_SHA:
        raise ValueError("The historical inventory digest differs")
    history = {(r["source"], r["tag"], r["style"]): r for r in json.loads(raw)}
    original = load_original(archived)
    original.codec.initialize()
    experiment = original.fit.experiment_module()
    experiment.unpack = original.previous.unpack
    experiment.WORK = original.previous.ROOT = work
    phase = "replay"
    rows = []
    old_images = []
    for source, tag, style in CONTROLS:
        old = history[source, tag, style]
        relative = Path(old["image"]).relative_to("results/A3/kodak24-new10/assets")
        image = archived / relative
        if original.previous.sha(image.read_bytes()) != old["image_sha256"]:
            raise ValueError(f"Archived image digest differs for {image}")
        frame, expected, _, _ = original.check_fit(archived / "fit", source, tag)
        row, = experiment.prepare(phase, tag, source, [style], frame, expected)
        for field in ("stream_sha256", "theta_sha256", "caption", "width", "height"):
            if row[field] != old[field]:
                raise ValueError(f"{source}/{tag}/{style}: {field} differs")
        row["style_sha256"] = old["style_sha256"]
        rows.append(row)
        old_images.append(image)
    if args.prepare_only:
        print(f"Verified {len(rows)} archived image hashes, content vectors and streams.")
        return
    experiment.render(phase, rows)
    results = []
    for row, old_image in zip(rows, old_images):
        current = work / phase / "out" / row["key"] / (row["style"] + ".png")
        digest = original.previous.receipt(current, row, phase)
        with Image.open(current) as a, Image.open(old_image) as b:
            change = np.abs(np.asarray(a.convert("RGB"), dtype=np.int16)
                            - np.asarray(b.convert("RGB"), dtype=np.int16))
        results.append(dict(id=f"{row['key']}/{row['style']}", stream_sha256=row["stream_sha256"],
                            archived_png_sha256=original.previous.sha(old_image.read_bytes()),
                            replay_png_sha256=digest, rgb_mae_8bit=float(change.mean()),
                            max_rgb_error_8bit=int(change.max()),
                            changed_pixel_fraction=float(np.any(change != 0, axis=2).mean())))
    target = work / "replay-controls.json"
    original.previous.save_json(target, results)
    print(f"Compared {len(results)} independently replayed control images.")


if __name__ == "__main__":
    main()
