"""Join the eight-rate images with uniform CPU scores and the available historical metrics."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path


MASTER = "2c6b7faf90fb852b8e93400d916e8a1fd4f816c1a10e86f09b4fc12892bd1bbd"
OLD_POINTS = "194db7a3a3417344729019aa6ad5151642c3a45f432c9fbdcbedf83a10653b1b"
KEY = ("source", "style", "tag", "image_sha256", "reference_sha256")
OLD_METRICS = ("psnr_db", "ssim", "ms_ssim", "dists", "clip_i", "csd", "target_rank",
               "liqe", "qualiclip", "qrealign")
DINO_METRICS = ("dino_cls", "dino_patch4x4_mean", "dino_patch_p20", "dino_mix")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def by_key(data):
    mapping = {tuple(r[k] for k in KEY): r for r in data}
    if len(mapping) != len(data):
        raise ValueError("Duplicate source/style/rate and image/reference identity")
    return mapping


def worker_receipts(args):
    checks = (
        (args.topiq, "official_topiq_nr_receipt.json", "outputs_sha256"),
        (args.lpips, "lpips_unified_receipt.json", "full_csv_sha256"),
        (args.dino_spatial, "dino_spatial_receipt.json", "outputs_sha256"),
        (args.clip_i, "clip_i_receipt.json", "full_csv_sha256"),
        (args.liqe, "liqe_receipt.json", "sha256"),
        (args.csd, "csd_receipt.json", "outputs_sha256"),
    )
    verified = {}
    for path, receipt_name, field in checks:
        if path is None:
            continue
        receipt = path.with_name(receipt_name)
        expected = json.loads(receipt.read_bytes())[field]
        if isinstance(expected, dict):
            expected = expected[path.name]
        if digest(path) != expected:
            raise ValueError(f"Scorer receipt differs for {path}")
        verified[receipt.name] = digest(receipt)
    return verified


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inventory","old-points","topiq","lpips","output"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--dino-spatial", type=Path, help="Eight-rate DINOv2 source/output pairs")
    p.add_argument("--clip-i", type=Path, help="Eight-rate official CLIP-I CPU replay")
    p.add_argument("--liqe", type=Path, help="Eight-rate official LIQE CPU replay")
    p.add_argument("--csd", type=Path, help="Eight-rate CSD target cosine and rank among 22 frozen centers")
    p.add_argument("--verify-receipts", action="store_true", help="Bind each scoring table to its recorded worker digest")
    args = p.parse_args()
    receipts = worker_receipts(args) if args.verify_receipts else {}
    if digest(args.inventory) != MASTER or digest(args.old_points) != OLD_POINTS:
        raise ValueError("Input differs from the fixed Kodak inventory or historical technical table")
    master = rows(args.inventory)
    identity, technical = by_key(master), by_key(rows(args.old_points))
    topiq, lpips = by_key(rows(args.topiq)), by_key(rows(args.lpips))
    spatial = by_key(rows(args.dino_spatial)) if args.dino_spatial else None
    if (len(identity) != 1920 or len(technical) != 960 or not technical.keys() <= identity.keys()
            or topiq.keys() != identity.keys() or lpips.keys() != identity.keys()):
        raise ValueError("Kodak source/style/rate/PNG memberships differ")
    added = ["official_topiq_nr_cpu", "lpips_cpu", "official_topiq_nr_historical", "lpips_historical", *OLD_METRICS]
    inputs = [args.inventory, args.old_points, args.topiq, args.lpips]
    if spatial is not None:
        if spatial.keys() != identity.keys():
            raise ValueError("DINOv2 source images, outputs or rate membership differ")
        added.extend(DINO_METRICS)
        inputs.append(args.dino_spatial)
    uniform = {}
    for columns, path in ((("clip_i_cpu",), args.clip_i), (("liqe_cpu",), args.liqe),
                          (("csd_cpu", "target_rank_cpu"), args.csd)):
        if path is None:
            continue
        scores = by_key(rows(path))
        if scores.keys() != identity.keys():
            raise ValueError(f"{columns} source images, outputs or rate membership differ")
        for column in columns:
            uniform[column] = scores
            added.append(column)
        inputs.append(path)
    coverage = {key:Counter() for key in added}
    out = []
    for item in master:
        key = tuple(item[k] for k in KEY)
        a,b,t = topiq[key],lpips[key],technical.get(key)
        if a["id"] != item["id"] or b["id"] != item["id"]:
            raise ValueError(f"ID and image SHA disagree for {key[:3]}")
        new = dict(official_topiq_nr_cpu=a["topiq_nr"], lpips_cpu=b["lpips_cpu"],
                   official_topiq_nr_historical=a["historical_topiq_nr"], lpips_historical=b["lpips_historical"])
        if t is not None:
            for old, value in ((t["topiq_nr"],a["historical_topiq_nr"]),(t["lpips"],b["lpips_historical"])):
                if not value or abs(float(old)-float(value)) > 1e-10:
                    raise ValueError(f"Historical metric mismatch for {key[:3]}")
        elif new["official_topiq_nr_historical"] or new["lpips_historical"]:
            raise ValueError(f"Unexpected historical value for supplemental image {key[:3]}")
        new.update({k:t[k] if t is not None else "" for k in OLD_METRICS})
        if spatial is not None:
            scores = spatial[key]
            if scores["id"] != item["id"]:
                raise ValueError(f"DINOv2 row ID differs for {key[:3]}")
            cls, grid, p20, mix = [float(scores[k]) for k in DINO_METRICS]
            if (not all(-1 <= value <= 1 for value in (cls, grid, p20, mix)) or
                    not math.isclose(mix, .5 * cls + .35 * grid + .15 * p20, rel_tol=0, abs_tol=1e-6)):
                raise ValueError(f"Inconsistent DINOv2 spatial scores for {key[:3]}")
            new.update({k:scores[k] for k in DINO_METRICS})
        for column, data in uniform.items():
            row = data[key]
            if row["id"] != item["id"] or not row[column]:
                raise ValueError(f"Missing {column} or mismatched row ID at {key[:3]}")
            if column == "target_rank_cpu" and float(row[column]) not in range(1, 23):
                raise ValueError(f"Invalid CSD rank at {key[:3]}")
            new[column] = row[column]
        for k, value in new.items():
            if value:
                if not math.isfinite(float(value)):
                    raise ValueError(f"Nonfinite {k} for {item['id']}")
                coverage[k][item["tag"]] += 1
        out.append({**item,**new})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    part=args.output.with_suffix(".csv.part")
    with part.open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream,fieldnames=[*master[0],*added])
        writer.writeheader()
        writer.writerows(out)
    part.replace(args.output)
    receipt=dict(rows=len(out), rates=sorted({r["tag"] for r in out}), coverage=coverage,
                 input_sha256={p.name:digest(p) for p in inputs},
                 verified_worker_receipts_sha256=receipts,
                 output_sha256=digest(args.output))
    args.output.with_suffix(".json").write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    main()
