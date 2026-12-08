"""Archive A6 receiver outputs and reproducibility inputs using their recorded identities."""
import argparse
import csv
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path("/root/a6")
WORK = ROOT / "work"
DEFAULT = Path("/root/repo/results/A6/ultralow-under-015")
STYLES = ("Vector", "Pop_Art", "LEGO", "Line", "Poly", "Origami", "Oil_Painting", "3D_Chibi", "Rick_Morty", "Ghibli")
TAGS = ("R_text", "R005", "R0075", "R010")
SOURCES = tuple(f"kodim{i:02d}" for i in range(1, 25))

def copy(source, target):
    if not source.is_file() or not source.stat().st_size:
        raise ValueError(f"Missing input {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)

def bundle(target, items):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        with ZipFile(partial, "w", compression=ZIP_DEFLATED, compresslevel=2) as archive:
            for path, name in items:
                if not path.is_file():
                    raise FileNotFoundError(path)
                archive.write(path, name)
        with ZipFile(partial) as archive:
            bad = archive.testzip()
            if bad:
                raise ValueError(f"Invalid ZIP entry {bad}")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--out", type=Path, default=DEFAULT)
    args = parser.parse_args()
    out = args.out
    if args.pilot and out == DEFAULT:
        parser.error("Choose a separate --out directory for the pilot")
    keys = [f"{src}-{tag}" for src in SOURCES for tag in TAGS]
    for key in keys:
        for name in ("content.bin", "reference.npy", "training.json"):
            copy(WORK / "fit" / key / name, out / "assets/fit" / key / name)
    wires = [(WORK / "ultralow/streams" / key / f"{style}.{mode}.bin", f"{key}/{style}.{mode}.bin")
             for key in keys for style in STYLES for mode in ("installed", "first-use")]
    bundle(out / "assets/wire-streams.zip", wires)
    sources = ("kodim03", "kodim13", "kodim23") if args.pilot else SOURCES
    rows = []
    for src in sources:
        packed = []
        for tag in TAGS:
            key = f"{src}-{tag}"
            for style in STYLES:
                stem = WORK / "ultralow/out" / key / style
                receipt = stem.with_suffix(".json")
                png = stem.with_suffix(".png")
                metadata = json.loads(receipt.read_bytes())
                digest = hashlib.sha256(png.read_bytes()).hexdigest()
                if (metadata["output_sha256"], metadata["source_id"], metadata["style_id"]) != (digest, key, style):
                    raise ValueError(f"Receiver receipt mismatch {png}")
                rel = f"{key}/{style}"
                if src in ("kodim03", "kodim23"):
                    path = f"a3-ultralow-images/{rel}.png"
                    copy(png, out / path)
                    copy(receipt, out / "a3-ultralow-images" / (rel + ".json"))
                else:
                    path = f"receiver-archives/{src}.zip!/{rel}.png"
                    packed.extend([(png, rel + ".png"), (receipt, rel + ".json")])
                rows.append((src, tag, style, path, digest, metadata["width"], metadata["height"]))
        if packed:
            bundle(out / "receiver-archives" / (src + ".zip"), packed)
    with (out / "receiver-images.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source", "tag", "style", "path", "sha256", "width", "height"])
        writer.writerows(rows)
    base = ROOT / "baselines"
    for family in ("vtm", "learned"):
        units = base / family
        items = [(p, p.relative_to(units)) for p in sorted((units / "assets").rglob("*")) if p.is_file()]
        if not items:
            raise ValueError(f"Missing baseline assets in {family}")
        for file in sorted(units.glob("*.csv")):
            copy(file, out / "baselines" / file.name)
            items.append((file, file.name))
        items.append((units / "receipt.json", "receipt.json"))
        bundle(out / "baselines" / f"{family}-streams-and-reconstructions.zip", items)
        copy(units / "receipt.json", out / "baselines" / (family + "_receipt.json"))
    for name in ("baselines_ultralow_scored.csv", "baselines_ultralow_coverage_scored.csv", "baseline_scoring_receipt.json"):
        copy(base / name, out / "baselines" / name)
    for name in ("codec_a3r4.py", "run_ultralow.py", "evaluate_ultralow.py", "score_baselines.py", "build_points_12rate.py",
                 "phase0_gate.py", "package_a6.py", "make_readme.py"):
        copy(ROOT / name, out / name)
    for name in ("aggregate_a6.py", "make_figures.py"):
        copy(ROOT / "tables" / name, out / name)
    for name in ("make_montage.py", "montage_receipt.json", "fig_kodim03_kodim23_005_vs_baselines.png"):
        copy(ROOT / "figures" / name, out / name)
    for name in ("lpips/lpips_a6.py", "clipcsd/clip_csd_a6.py", "scripts/a6_learned_ultralow.py", "scripts/a6_report.py",
                 "run_phase1.sh", "package_delivery.sh"):
        copy(ROOT / name, out / "reproduce" / name)
    for file in sorted((base / "vtm/scripts").glob("*.py")):
        copy(file, out / "reproduce/vtm" / file.name)
    copy(ROOT / "verify/verify_a6.py", out / "verify_a6.py")
    copy(WORK / "phase0_reframe_check24.csv", out / "phase0_reframe_check.csv")
    copy(WORK / "evaluation/phase0_gate.json", out / "phase0_gate.json")
    copy(WORK / "evaluation/phase0_points.csv", out / "pilot" / "phase0_points.csv")
    if args.pilot:
        nr = WORK / "evaluation/official_nr_receipt.json"
        if json.loads(nr.read_bytes())["rows"] != 120:
            raise ValueError("Expected a three-source official NR receipt")
        copy(nr, out / "pilot/official_nr_receipt.json")
    if not args.pilot:
        raw = WORK / "evaluation"
        target = out / "audit/backend-scores"
        def read_rows(path):
            with path.open(encoding="utf-8-sig", newline="") as stream:
                return list(csv.DictReader(stream))
        ordered_ids = [row["id"] for row in read_rows(raw / "points_inputs.csv")]
        points = {row["id"]: row for row in read_rows(out / "a3_ultralow_points.csv")}
        lpips = json.loads((raw / "points_lpips.csv").read_bytes())["lpips"]
        clip_csd = read_rows(raw / "points_clipcsd.csv")
        if len(set(ordered_ids)) != 960 or set(ordered_ids) != set(points) or len(lpips) != len(ordered_ids):
            raise ValueError("LPIPS source identity mismatch")
        if len(clip_csd) != 960 or {r["id"] for r in clip_csd} != set(points):
            raise ValueError("CLIP/CSD source identity mismatch")
        for key, value in zip(ordered_ids, lpips):
            if float(points[key]["lpips_cpu"]) != float(value):
                raise ValueError(f"LPIPS output mismatch for {key}")
        for row in clip_csd:
            for metric in ("clip_i_cpu", "csd_cpu", "target_rank_cpu"):
                if float(points[row["id"]][metric]) != float(row[metric]):
                    raise ValueError(f"{metric} output mismatch for {row['id']}")
        for srcname, dstname in (("points_lpips.csv", "lpips.json"), ("points_clipcsd.csv", "clip_csd.csv"),
                                 ("points_inputs.csv", "points_inputs.csv")):
            copy(raw / srcname, target / dstname)
        receipt = {"comparison": "full per-image score table versus raw inference", "rows": 960,
                   "matched_metrics": ["lpips_cpu", "clip_i_cpu", "csd_cpu", "target_rank_cpu"],
                   "sha256": {name: hashlib.sha256((target / name).read_bytes()).hexdigest()
                              for name in ("lpips.json", "clip_csd.csv", "points_inputs.csv")}}
        (target / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n")

    print(f"Packaged {len(keys)} fitted packets, {len(wires)} wire files and {len(rows)} receipt-verified receiver PNGs.")

if __name__ == "__main__":
    main()


