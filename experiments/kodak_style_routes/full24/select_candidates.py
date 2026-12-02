"""Score matching route-4 candidates and publish the selected image/receipt/package."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import zipfile

from PIL import Image, ImageFilter

from experiments.kodak_style_routes.full24.report import (
    atomic_json, measure_csd, np, pixels, relative, sha, structural_similarity,
)
from experiments.kodak_style_routes.full24.tune import BASE, BASELINE, HERE

POLICY = dict(csd_gain=.015, max_ssim_loss=.035, max_structure_loss=.025,
              ssim_recovery=.030, min_structure_recovery=.005, max_csd_loss=.010)
METRICS = ("image", "ssim", "structure", "csd", "top1", "sha256")


def structure(path, size):
    with Image.open(path) as image:
        gray = image.convert("L").resize(size, Image.Resampling.BICUBIC)
        return np.asarray(gray.filter(ImageFilter.GaussianBlur(2)))


def observe(path, source, style, recipe, raw, low, low_size, assets):
    parts = (path, path.with_suffix(".json"), path.with_suffix(".zip"))
    if not all(part.is_file() for part in parts):
        return None
    receipt = json.loads(parts[1].read_bytes())
    fingerprint = sha(path)
    expected = dict(source_id=source["id"], style_id=style, arm="both",
                    seed=42, output_sha256=fingerprint, native_cfg=False)
    expected.update({("denoise_steps" if key == "steps" else key): value
                     for key, value in recipe.items()})
    width, height = (576, 384) if source["width"] > source["height"] else (384, 576)
    expected.update(width=width, height=height, output_size=[width, height])
    if any(receipt.get(key) != val for key, val in expected.items()):
        mismatch = [key for key, val in expected.items() if receipt.get(key) != val]
        raise ValueError(f"Unexpected candidate receipt {parts[1]} ({mismatch})")
    with zipfile.ZipFile(parts[2]) as archive:
        if archive.testzip() or json.loads(archive.read("generation.json")) != receipt:
            raise ValueError(f"Invalid candidate bundle: {parts[2]}")
    with Image.open(path) as opened:
        if opened.size != (width, height):
            raise ValueError(f"Unexpected dimensions: {path}")
    options = dict(data_range=255, gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
    assets[fingerprint] = path
    return dict(status="observed", source=source["id"], style=style,
                source_sha256=source["sha256"], output_sha256=fingerprint, path=path,
                ssim=float(structural_similarity(raw, pixels(path, raw.shape[1::-1]),
                                                 channel_axis=-1, **options)),
                structure=float(structural_similarity(low, structure(path, low_size), **options)))


def choose(baseline, adaptive):
    csd, ssim, coarse = (adaptive[key] - baseline[key] for key in ("csd", "ssim", "structure"))
    if (csd >= POLICY["csd_gain"] and ssim >= -POLICY["max_ssim_loss"]
            and coarse >= -POLICY["max_structure_loss"]):
        return "adaptive", "style_gain_within_structure_limits"
    if (ssim >= POLICY["ssim_recovery"] and coarse >= POLICY["min_structure_recovery"]
            and csd >= -POLICY["max_csd_loss"]):
        return "adaptive", "structure_recovery_within_style_limit"
    return "baseline", "adaptive_thresholds_unmet"


def publish(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".zip", ".json"):
        part = source.with_suffix(suffix)
        final = target.with_suffix(suffix)
        if final.is_file() and sha(part) == sha(final):
            continue
        temp = final.with_suffix(suffix + ".select-part")
        temp.unlink(missing_ok=True)
        try:
            os.link(part, temp)
        except OSError:
            shutil.copyfile(part, temp)
        temp.replace(final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+")
    parser.add_argument("--input", type=Path, default=HERE / "input")
    parser.add_argument("--out", type=Path, default=BASE / "out")
    parser.add_argument("--report", type=Path, default=HERE / "report")
    args = parser.parse_args()
    args.report.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.input / "manifest.json").read_bytes())
    recipes = json.loads((HERE / "recipes.json").read_bytes())
    source_ids = [s["id"] for s in manifest["sources"]]
    style_ids = [s["id"] for s in manifest["styles"]]
    if args.sources and set(args.sources) - set(source_ids):
        parser.error("Unknown source IDs")
    selection = args.report / "selection.csv"
    rows = {}
    if selection.is_file() and args.sources:
        with selection.open(encoding="utf-8-sig", newline="") as stream:
            rows.update({(row["source"], row["style"]): row for row in csv.DictReader(stream)})
    assets, candidates, cells = {}, [], {}
    for source in manifest["sources"]:
        source_id = source["id"]
        if args.sources and source_id not in args.sources:
            continue
        raw_path = args.input / source["path"]
        if sha(raw_path) != source["sha256"]:
            raise ValueError(f"Source hash mismatch: {raw_path}")
        raw = pixels(raw_path)
        low_size = (96, 64) if source["width"] > source["height"] else (64, 96)
        low = structure(raw_path, low_size)
        assets[source["sha256"]] = raw_path
        for style in style_ids:
            observed = {}
            for arm, recipe in (("baseline", BASELINE), ("adaptive", recipes[source_id][style])):
                candidate = observe(args.out / f"full24_{arm}" / source_id / f"{style}.png",
                                    source, style, recipe, raw, low, low_size, assets)
                if candidate:
                    observed[arm] = candidate
                    candidates.append(candidate)
            cells[source_id, style] = observed
    provenance = measure_csd(assets, candidates, manifest, args.report) if candidates else None
    for (source, style), observed in cells.items():
        row = dict(source=source, style=style, status="pending", selected="", reason="missing_pair",
                   selected_image="", selected_sha256="")
        for arm in ("baseline", "adaptive"):
            candidate = observed.get(arm, {})
            for key in METRICS:
                row[f"{arm}_{key}"] = candidate.get(key, "")
            if candidate:
                row[f"{arm}_image"] = relative(candidate["path"], args.report)
                row[f"{arm}_sha256"] = candidate["output_sha256"]
        if len(observed) == 2:
            arm, reason = choose(observed["baseline"], observed["adaptive"])
            target = args.out / "full24" / source / f"{style}.png"
            publish(observed[arm]["path"], target)
            row.update(status="paired", selected=arm, reason=reason,
                       selected_image=relative(target, args.report),
                       selected_sha256=observed[arm]["output_sha256"])
        rows[source, style] = row
    ordered = [rows[s, t] for s in source_ids for t in style_ids if (s, t) in rows]
    temporary = selection.with_suffix(".csv.part")
    with temporary.open(mode="w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ordered[0]))
        writer.writeheader()
        writer.writerows(ordered)
    temporary.replace(selection)
    provenance_path = args.report / "selection_provenance.json"
    if provenance is not None or not provenance_path.exists():
        atomic_json(provenance_path, dict(
            policy=POLICY, csd=provenance,
            recipes_sha256=sha(HERE / "recipes.json"), selector_sha256=sha(Path(__file__)),
            raw_manifest_sha256=sha(args.input / "manifest.json"),
            low_frequency_ssim="64 by 96 orientation-preserving luminance, bicubic, blur radius 2",
            purpose="candidate selection on measured cells"))
    print(f"{sum(row['status'] == 'paired' for row in ordered)} paired selections")


if __name__ == "__main__":
    main()
