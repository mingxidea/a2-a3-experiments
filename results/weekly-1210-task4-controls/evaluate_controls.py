"""Verify the four Kodak24 groups and report source-cluster bootstrap estimates."""
import argparse
from collections import Counter
import json
import hashlib
import struct
from concurrent.futures import ThreadPoolExecutor
import itertools
from pathlib import Path
import sys

import numpy as np
from PIL import Image

METRICS = ("psnr_db", "ssim", "ms_ssim", "ms_ssim_rgb", "dists", "lpips_cpu",
           "dino_mix", "dino_cls", "clip_i_cpu", "csd_cpu", "csd_top1",
           "nr_r03_target_style_score", "nr_r03_selectivity", "official_topiq_nr_cpu", "liqe_cpu")
ARCHIVE_TAGS = ("R_text", "R015", "R055", "R120", "R220")


def dimensions(path):
    with Image.open(path) as image:
        return image.size


def prepare(stage0, args):
    archive = {(r["source"], r["style"]): r for r in stage0.read(args.stage0_csv) if r["tag"] == "R220"}
    expected = set(itertools.product(stage0.SOURCES, stage0.STYLES))
    if set(archive) != expected:
        raise ValueError("Stage 0 is missing R220 pairs")
    references = {source: (args.references / f"{source}.png").resolve() for source in stage0.SOURCES}
    hashes = {source: stage0.digest(path) for source, path in references.items()}
    if len(set(hashes.values())) != 24:
        raise ValueError("Source hashes must be distinct")
    sizes = {source: dimensions(path) for source, path in references.items()}
    if Counter(sizes.values()) != {(768, 512): 18, (512, 768): 6}:
        raise ValueError("Source orientation roster differs from Kodak24")
    donors = {}
    for size in sorted(set(sizes.values())):
        sources = [source for source, dim in sizes.items() if dim == size]
        donors.update(zip(sources, sources[1:] + sources[:1]))
    rows = []
    for source, style in sorted(expected):
        donor = donors[source]
        original = archive[donor, style]
        reference = references[source]
        image = (args.images / f"{donor}-R220" / f"{style}.png").resolve()
        if (donor == source or hashes[source] != archive[source, style]["reference_sha256"]
                or hashes[donor] != original["reference_sha256"]
                or hashes[donor] == hashes[source] or sizes[donor] != sizes[source]):
            raise ValueError(f"Invalid source/reference identity for {source}/{donor}/{style}")
        if not image.is_file():
            if args.allow_partial:
                continue
            raise FileNotFoundError(image)
        if dimensions(image) != sizes[source] or stage0.digest(image) != original["image_sha256"]:
            raise ValueError(f"Archive image mismatch: {image}")
        rows.append(dict(id=f"mismatch-{source}-{style}", source=source, donor_source=donor,
                         style=style, tag="mismatch", image=str(image), reference=str(reference),
                         image_sha256=original["image_sha256"], reference_sha256=hashes[source],
                         donor_reference_sha256=hashes[donor], width=sizes[source][0],
                         height=sizes[source][1]))
    if not rows:
        raise ValueError("No validated R220 images")
    stage0.write_rows(args.out / "mismatch_inputs.csv", rows)


def check_indep(stage0, args):
    rows = stage0.read(args.input)
    expected = set(itertools.product(stage0.SOURCES, stage0.STYLES))
    observed = {(r["source"], r["style"]) for r in rows}
    if (not observed or not observed <= expected or len(observed) != len(rows)
            or (observed != expected and not args.allow_partial)):
        raise ValueError("Independent image roster changed or has duplicate conditions")
    descriptions = json.loads(args.style_prompts.read_bytes())
    registry = json.loads(args.style_prompts.with_name("manifest.json").read_bytes())
    style_registry = {entry["id"]: (i, entry["bank_sha256"])
                      for i, entry in enumerate(registry["styles"])}
    wire_dir = (args.assets or args.input.parent) / "wire"
    wire_info = {}
    for style in {style for _, style in observed}:
        index, bank_sha = style_registry[style]
        installed = (wire_dir / f"{style}.installed.bin").read_bytes()
        first_use = (wire_dir / f"{style}.first-use.bin").read_bytes()
        prefix = struct.Struct(">BI")
        request = prefix.pack(3, 1) + bytes([index])
        if installed != request or len(first_use) < prefix.size:
            raise ValueError(f"Installed wire is not a single six-byte style request: {style}")
        kind, size = prefix.unpack_from(first_use)
        bank_end = prefix.size + size
        if (kind != 2 or first_use[bank_end:] != request
                or hashlib.sha256(first_use[prefix.size:bank_end]).hexdigest() != bank_sha):
            raise ValueError(f"First-use wire is not style bank plus request: {style}")
        wire_info[style] = len(installed), len(first_use), hashlib.sha256(installed).hexdigest(), hashlib.sha256(first_use).hexdigest()
    archive = {(r["source"], r["style"]): r for r in stage0.read(args.stage0_csv) if r["tag"] == "R220"}
    records = []
    image_hashes = set()
    for r in rows:
        source, style = r["source"], r["style"]
        image = (args.assets / "images" / source / f"{style}.png"
                 if args.assets else Path(r["image"]))
        reference = (args.references / f"{source}.png"
                     if args.references else Path(r["reference"]))
        r.update(image=str(image.resolve()), reference=str(reference.resolve()))
        receipt = json.loads(image.with_suffix(".json").read_bytes())
        size = dimensions(reference)
        sha_image, sha_ref = stage0.digest(image), stage0.digest(reference)
        installed_bytes, first_use_bytes, installed_sha, first_use_sha = wire_info[style]
        checks = (
            receipt.get("seed") == 1000 + int(source.removeprefix("kodim")),
            receipt.get("source") == source and receipt.get("style") == style,
            receipt.get("positive_prompt") == descriptions[style].strip(),
            receipt.get("negative_prompt") == "" and not receipt.get("caption"),
            receipt.get("content_payload_bytes") == 0,
            tuple(receipt.get("content_profile", ())) == (1, 32768, 0),
            receipt.get("denoise_steps") == 30 and receipt.get("cfg") == 4,
            receipt.get("schedule", {}).get("alpha") == [.65, .65],
            receipt.get("schedule", {}).get("style") == [1, 1],
            sha_image == receipt.get("output_sha256") and sha_image not in image_hashes,
            sha_ref == archive[source, style]["reference_sha256"],
            size == dimensions(image) == (receipt.get("width"), receipt.get("height")),
            sha_image != archive[source, style]["image_sha256"],
            receipt.get("schedule", {}).get("neutral_steps") == 0,
            receipt.get("schedule", {}).get("gamma") == 1 and receipt.get("native_cfg") is True,
            receipt.get("sigma") == 1,
            installed_sha == receipt.get("installed_sha256"),
            first_use_sha == receipt.get("first_use_sha256"),
            float(r["installed_bpp"]) == installed_bytes * 8 / 393216,
            float(r["first_use_bpp"]) == first_use_bytes * 8 / 393216,
        )
        if not all(checks):
            failed = [index for index, passed in enumerate(checks, 1) if not passed]
            raise ValueError(f"Independent control failed checks {failed}: {source}/{style}")
        image_hashes.add(sha_image)
        records.append(dict(r, tag="indep", seed=receipt["seed"], image_sha256=sha_image,
                            reference_sha256=sha_ref, installed_bytes=installed_bytes,
                            first_use_bytes=first_use_bytes, content_payload_bytes=0))
    stage0.write_rows(args.output, records)


def fr_score(stage0, args):
    rows = stage0.read(args.input)
    if args.pixels_only:
        def score(image, reference):
            return stage0.pixels(stage0.rgb(image), stage0.rgb(reference))
    else:
        metric = stage0.FullReference(args.device, args.torch_hub, include_rgb_ms=True)
        score = metric.score

    def one(row):
        return dict(**row, **score(row["image"], row["reference"]))

    with ThreadPoolExecutor(max_workers=args.workers if args.pixels_only else 1) as pool:
        result = list(pool.map(one, rows))
    stage0.write_rows(args.output, result)


def stitch(stage0, args):
    inputs = stage0.read(args.input)
    fr = {r["id"]: r for r in stage0.read(args.fr)}
    neural = {r["id"]: r for r in stage0.read(args.neural)} if args.neural else {}
    caches = {}
    for folder in args.cache:
        for path in sorted(folder.glob("*.json")):
            if path.name.endswith(".receipt.json"):
                continue
            data = json.loads(path.read_bytes())
            if all((r["image_sha256"] + "/" + r["reference_sha256"]) in data for r in inputs):
                caches[path.stem] = data
    ids = {r["id"] for r in inputs}
    if ids != set(fr) or (args.neural and ids != set(neural)):
        raise ValueError("Control metric ID sets differ")
    invariant = {}
    if args.a6_csv:
        invariant = {(r["source"], r["style"]): r for r in stage0.read(args.a6_csv)
                     if r["tag"] == "R220"}
    rows = []
    for row in inputs:
        image_metrics = neural.get(row["id"], {})
        pixel_metrics = fr[row["id"]]
        for records in (image_metrics, pixel_metrics):
            for field in ("image_sha256", "reference_sha256"):
                if field in records and records[field] != row[field]:
                    raise ValueError(f"Evaluation {field} changed: {row['id']}")
        scores = dict(image_metrics, **pixel_metrics)
        key = row["image_sha256"] + "/" + row["reference_sha256"]
        for cache in caches.values():
            scores.update({k: v for k, v in cache[key].items() if not scores.get(k)})
        for archived_name, result_name in (("lpips", "lpips_cpu"),
                                           ("topiq_nr", "official_topiq_nr_cpu"),
                                           ("liqe", "liqe_cpu")):
            if not scores.get(result_name) and archived_name in scores:
                scores[result_name] = scores[archived_name]
        donor = invariant.get((row.get("donor_source"), row["style"]))
        if donor:
            if donor["image_sha256"] != row["image_sha256"]:
                raise ValueError(f"Image hash mismatch for archived invariant scores: {row['id']}")
            for key in ("csd_top1", "nr_r03_target_style_score", "nr_r03_selectivity",
                        "official_topiq_nr_cpu", "liqe_cpu"):
                if not scores.get(key):
                    scores[key] = donor.get(key, "")
        rows.append(dict(row, **{m: scores.get(m, "") for m in METRICS},
                         **{k: v for k, v in scores.items() if k.startswith("nr_r03_prediction_")}))
    style_cells = {}
    for row in rows:
        style_cells.setdefault(row["source"], []).append(row)
    for cell in style_cells.values():
        if len(cell) == 10:
            for row in cell:
                key = "nr_r03_prediction_" + row["style"]
                if row.get("nr_r03_selectivity") == "" and all(key in other for other in cell):
                    own = float(row[key])
                    rest = [float(other[key]) for other in cell if other["style"] != row["style"]]
                    row["nr_r03_selectivity"] = sum((own > val) + .5*(own == val) for val in rest)/9
    stage0.write_rows(args.output, rows)


def report(stage0, args):
    stage0_rows = stage0.read(args.stage0_csv)
    archived_metrics = {(r["source"], r["style"], r["tag"]): r for r in stage0.read(args.a6_csv)}
    raw_csd = {(r["source"], r["style"], r["tag"]): r
               for path in args.archive_csd for r in stage0.read(path)}
    tiers = {tag: {} for tag in ARCHIVE_TAGS}
    for row in stage0_rows:
        tag = row["tag"]
        if tag not in tiers:
            continue
        key = row["source"], row["style"]
        previous = archived_metrics.get((*key, tag))
        if previous:
            for field in ("image_sha256", "reference_sha256"):
                if row[field] != previous[field]:
                    raise ValueError(f"Archived {field} disagreement: {key}/{tag}")
        tiers[tag][key] = dict(previous or {}, **row)
        csd = raw_csd.get((*key, tag))
        if csd:
            for field in ("image_sha256", "reference_sha256"):
                if row[field] != csd[field]:
                    raise ValueError(f"Archived CSD {field} disagreement: {key}/{tag}")
            if csd.get("csd_top1") and previous and float(csd["csd_top1"]) != float(previous["csd_top1"]):
                raise ValueError(f"Archived CSD Top-1 disagreement: {key}/{tag}")
            if csd.get("target_rank_cpu") and csd.get("csd_top1") and (int(float(csd["target_rank_cpu"])) == 1) != bool(float(csd["csd_top1"])):
                raise ValueError(f"Archived CSD rank disagrees with Top-1: {key}/{tag}")
            tiers[tag][key]["csd_cpu"] = csd["csd_cpu"]
    for name, path in (("mismatch", args.mismatch), ("indep", args.indep)):
        if path:
            tiers[name] = {(row["source"], row["style"]): row for row in stage0.read(path)}

    expected = list(itertools.product(stage0.SOURCES, stage0.STYLES))
    rng = np.random.default_rng(20261210)

    def values(tier, metric):
        raw = [tiers[tier].get(key, {}).get(metric, "") for key in expected]
        return np.array([float(v) if v else np.nan for v in raw]).reshape(24, 10)

    samples = {}

    def summarize(block):
        valid = np.isfinite(block).all(axis=1)
        centers = block[valid].mean(axis=1)
        if not len(centers):
            return None
        if len(centers) not in samples:
            samples[len(centers)] = rng.integers(len(centers), size=(10000, len(centers)))
        ci = np.percentile(centers[samples[len(centers)]].mean(axis=1), [2.5, 97.5])
        return dict(mean=float(centers.mean()), ci_low=float(ci[0]), ci_high=float(ci[1]),
                    n_source=len(centers), n_pair=len(centers)*10,
                    scope="Kodak24" if len(centers) == 24 else "partial_complete_source_grid")

    summaries = []
    for tier in tiers:
        for metric in METRICS:
            estimate = summarize(values(tier, metric))
            if estimate:
                summaries.append(dict(tier=tier, metric=metric, **estimate))
    comparisons = []
    links = [("indep", "mismatch"), ("R_text", "indep"), ("R_text", "mismatch")]
    links.extend((tag, "R_text") for tag in ARCHIVE_TAGS if tag != "R_text")
    links.append(("R220", "mismatch"))
    for high, low in links:
        if high not in tiers or low not in tiers:
            continue
        for metric in METRICS:
            estimate = summarize(values(high, metric) - values(low, metric))
            if estimate:
                comparisons.append(dict(left=high, right=low, metric=metric, **estimate))
    stage0.write_rows(args.out / "four_tier_summary.csv", summaries)
    stage0.atomic(args.out / "paired_comparisons.json",
                  json.dumps(dict(seed=20261210, iterations=10000, cluster="reference_source",
                                  delta="left_minus_right", comparisons=comparisons), indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage0-code", type=Path, required=True)
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("prepare")
    command.add_argument("--stage0-csv", type=Path, required=True)
    command.add_argument("--references", type=Path, required=True)
    command.add_argument("--images", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--allow-partial", action="store_true")
    command.set_defaults(run=prepare)
    command = commands.add_parser("check-indep")
    command.add_argument("--input", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--style-prompts", type=Path, required=True)
    command.add_argument("--stage0-csv", type=Path, required=True)
    command.add_argument("--assets", type=Path)
    command.add_argument("--references", type=Path)
    command.add_argument("--allow-partial", action="store_true")
    command.set_defaults(run=check_indep)
    command = commands.add_parser("fr")
    command.add_argument("--input", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--pixels-only", action="store_true")
    command.add_argument("--device", default="cpu")
    command.add_argument("--workers", type=int, default=4)
    command.add_argument("--torch-hub", type=Path)
    command.set_defaults(run=fr_score)
    command = commands.add_parser("stitch")
    command.add_argument("--input", type=Path, required=True)
    command.add_argument("--fr", type=Path, required=True)
    command.add_argument("--neural", type=Path)
    command.add_argument("--cache", type=Path, action="append", default=[])
    command.add_argument("--a6-csv", type=Path)
    command.add_argument("--output", type=Path, required=True)
    command.set_defaults(run=stitch)
    command = commands.add_parser("report")
    command.add_argument("--stage0-csv", type=Path, required=True)
    command.add_argument("--a6-csv", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--mismatch", type=Path)
    command.add_argument("--archive-csd", type=Path, action="append", default=[])
    command.add_argument("--indep", type=Path)
    command.set_defaults(run=report)
    args = parser.parse_args()
    sys.path.insert(0, str(args.stage0_code.resolve()))
    import baseline
    args.run(baseline, args)


if __name__ == "__main__":
    main()











