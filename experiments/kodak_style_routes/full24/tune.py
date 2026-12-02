"""Prepare one deterministic adaptive route-4 recipe per Kodak/style pair."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
BASELINE = dict(sigma=.62, cfg=2.8, steps=18, style_gain=3, content_gain=1)
PAINTERLY = {"Oil_Painting", "Picasso", "Pop_Art"}
CONTOUR = {"Line", "Vector", "Snoopy", "American_Cartoon", "Jojo", "Rick_Morty",
           "Irasutoya", "Ghibli", "Paper_Cutting"}
MATERIAL = {"Clay_Toy", "Fabric", "LEGO", "Origami", "3D_Chibi"}


def describe(path):
    with Image.open(path) as image:
        gray = image.convert("L")
        gray.thumbnail((384, 384), Image.Resampling.LANCZOS)
        blurred = np.asarray(gray.filter(ImageFilter.GaussianBlur(1.4)), dtype=float) / 255
        luminance = np.asarray(gray, dtype=float) / 255
    dx = np.diff(blurred, axis=1)[:-1, :]
    dy = np.diff(blurred, axis=0)[:, :-1]
    return dict(texture=float(np.abs(luminance - blurred).mean()),
                contrast=float(np.quantile(luminance, .95) - np.quantile(luminance, .05)),
                edges=float((np.hypot(dx, dy) > .04).mean()))


def proposed(style, rank, scene):
    style_cost = np.clip(-rank["mean_delta_ssim"] / .14, 0, 1)
    weak_style = np.clip((.06 - rank["mean_delta_csd"]) / .10, 0, 1)
    texture, contrast, edges = (scene[k] - .5 for k in ("texture", "contrast", "edges"))
    if style in {"Chinese_Ink", "Van_Gogh"}:
        sigma, cfg, gain, steps = .78, 4, 1.5, 24
    elif style == "Line":
        sigma, cfg, gain, steps = .57, 3.15, 2.05, 20
    elif style == "3D_Chibi":
        sigma, cfg, gain, steps = .55, 3.05, 2.65, 20
    elif style in PAINTERLY:
        sigma, cfg, gain, steps = .69, 3.35, 2.40, 22
    elif style in CONTOUR:
        sigma, cfg, gain, steps = .64, 3.30, 2.55, 20
    elif style in MATERIAL:
        sigma, cfg, gain, steps = .66, 3.10, 2.65, 22
    else:
        sigma, cfg, gain, steps = .65, 3.10, 2.75, 20
    sigma -= .056 * texture + .044 * edges + .025 * style_cost
    cfg += .25 * weak_style - .28 * contrast
    gain += .35 * weak_style - .40 * texture - .28 * style_cost
    return dict(sigma=round(float(np.clip(sigma, .50, .83)), 3),
                cfg=round(float(cfg), 3), steps=steps,
                style_gain=round(float(gain), 3), content_gain=1)


def main():
    manifest = json.loads((HERE / "input/manifest.json").read_bytes())
    priors = BASE / "out/route4/style_lora_ranked.csv"
    with priors.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ranks = {row["style"]: {key: float(row[key]) for key in ("mean_delta_csd", "mean_delta_ssim")}
             for row in rows if row["style"] != "all"}
    raw = {}
    for source in manifest["sources"]:
        path = HERE / "input" / source["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError(f"Source hash mismatch: {path}")
        raw[source["id"]] = describe(path)
    names = list(next(iter(raw.values())))
    ordered = {key: sorted(scene[key] for scene in raw.values()) for key in names}
    normalized = {source: {key: (np.searchsorted(ordered[key], scene[key], side="left")
                                + np.searchsorted(ordered[key], scene[key], side="right") - 1)
                            / (2 * (len(raw) - 1)) if len(raw) > 1 else .5
                           for key in names}
                  for source, scene in raw.items()}
    recipes = {source: {style["id"]: proposed(style["id"], ranks[style["id"]], scene)
                        for style in manifest["styles"]}
               for source, scene in normalized.items()}
    for name, contents in (
        ("recipes.json", recipes),
        ("scene_features.json", dict(features=raw, relative_ranks=normalized, baseline=BASELINE,
                                     prior_sha256=hashlib.sha256(priors.read_bytes()).hexdigest())),
    ):
        (HERE / name).write_text(json.dumps(contents, indent=2) + "\n", encoding="utf-8")
    print(f"{len(recipes)} scenes, {sum(map(len, recipes.values()))} recipes")


if __name__ == "__main__":
    main()
