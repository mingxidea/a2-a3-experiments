"""Reproduce historical Kodak LPIPS controls, then score the four added rates on CPU."""
import argparse
from collections import defaultdict
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
from tempfile import TemporaryDirectory


OLD = ("R020", "R055", "R120", "R160")
NEW = ("R015", "R035", "R080", "R220")
STYLES = ("Vector", "Pop_Art", "LEGO", "Line", "Poly", "Origami", "Oil_Painting",
          "3D_Chibi", "Rick_Morty", "Ghibli")
SOURCES = tuple(f"kodim{i:02d}" for i in range(1, 25))
TOLERANCE = 1e-5
PINNED = {
    "results/A3/rd-k32768/score.py": "0fefbaaeae26e6d99419f084402c7481ab3212d7c3e877c0b50c910786bc7fa9",
    "experiments/codec_demo/evaluate.py": "16c66d4973e3988b14e5c9b41e55a75237b778a1de44bc41ca1efee1029dbecf",
    "experiments/codec_demo/fr_supplement.py": "f1bd6da24bd68edad2a0d4eb42ae6c721d62201eebe0e312348bf9abc2eb1474",
    "results/A3/kodak24-new10/a3_kodak24_points.csv": "194db7a3a3417344729019aa6ad5151642c3a45f432c9fbdcbedf83a10653b1b",
    "results/A3/kodak24-new10/evaluation/scores/lpips.receipt.json": "8ce87076c9783fa44a15fc1f37d32095a69d2995bf92739d0ac8114c716bcab2",
}
MASTER_SHA = "2c6b7faf90fb852b8e93400d916e8a1fd4f816c1a10e86f09b4fc12892bd1bbd"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(path, expected):
    if sha(path) != expected:
        raise ValueError(f"SHA-256 differs: {path}")
    return path


def read_table(path, tags):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, strict=True):
            key = row["source"], row["tag"], row["style"]
            if key in rows:
                raise ValueError(f"Duplicate {key} in {path.name}")
            rows[key] = row
    expected = {(s, t, p) for s in SOURCES for t in tags for p in STYLES}
    if rows.keys() != expected:
        raise ValueError(f"Missing or unexpected Kodak rows in {path.name}")
    return rows


def csv_file(path, rows):
    staged = path.with_suffix(".csv.part")
    with staged.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    staged.replace(path)


def run(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    if torch.cuda.is_available():
        raise RuntimeError("This audit requires an isolated CPU process")
    for name, digest in PINNED.items():
        check(args.old_repo / name, digest)
    check(args.master, MASTER_SHA)
    old_root = args.old_repo / "results/A3/kodak24-new10"
    old = read_table(old_root / "a3_kodak24_points.csv", OLD)
    master = read_table(args.master, (*OLD, *NEW))
    receipt = json.loads((old_root / "evaluation/scores/lpips.receipt.json").read_bytes())
    refs = {}
    for key, row in master.items():
        source, tag, style = key
        if (row["id"] != f"{source}-{tag}/{style}" or
                row["asset_set"] != ("original" if tag in OLD else "new")):
            raise ValueError(f"Invalid rate attribution: {key}")
        if tag in OLD and any(row[k] != old[key][k] for k in ("image_sha256", "reference_sha256")):
            raise ValueError(f"Historical row differs: {key}")
        digest = row["reference_sha256"]
        if source not in refs:
            refs[source] = (check(args.new_assets / "results/reference" / f"{source}.png", digest), digest)
        if refs[source][1] != digest:
            raise ValueError(f"Reference mismatch for {source}")
    spec = importlib.util.spec_from_file_location("historical_kodak_scorer", args.old_repo / "results/A3/rd-k32768/score.py")
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    weights = {Path(k).name: v for k, v in scorer.weights("lpips", args.torch_hub).items()}
    historical_weights = {k.replace("\\", "/").rsplit("/", 1)[-1]: v for k, v in receipt["weights_sha256"].items()}
    if weights != historical_weights:
        raise ValueError("LPIPS backbone or calibration weights differ from the archived scorer")
    # The historical evaluate.py creates a generic output directory at import.
    # LPIPS receives both absolute input paths directly and needs no project writes.
    with TemporaryDirectory(prefix="lpips-import-") as scratch:
        os.environ["CODEC_PROJECT_ROOT"] = scratch
        calc = scorer.build("lpips", args.torch_hub)

    def score(row, path):
        img = check(path, row["image_sha256"])
        value = float(calc(img, refs[row["source"]][0], row["style"])["lpips"])
        if not math.isfinite(value):
            raise ValueError(f"Nonfinite LPIPS: {row['source']} {row['tag']} {row['style']}")
        return dict(id=f"{row['source']}-{row['tag']}/{row['style']}", source=row["source"], style=row["style"],
                    tag=row["tag"], image_sha256=row["image_sha256"], reference_sha256=row["reference_sha256"],
                    lpips=value)

    args.output.mkdir(parents=True, exist_ok=True)
    controls = []
    # One prespecified case for every original rate × style. Rotate the 24 sources.
    for i, tag in enumerate(OLD):
        for j, style in enumerate(STYLES):
            key = (SOURCES[(10*i + j) % 24], tag, style)
            row = old[key]
            result = score(row, args.old_repo / row["image"])
            reference = float(row["lpips"])
            controls.append(dict(**result, archived_lpips=reference, difference=result["lpips"] - reference))
    controls_file = args.output / "lpips_controls.csv"
    csv_file(controls_file, controls)
    errors = [abs(r["difference"]) for r in controls]
    print(f"Old controls {len(controls)}, maximum absolute difference {max(errors):.9g}", flush=True)
    within_tolerance = max(errors) <= TOLERANCE
    if not within_tolerance:
        print("Controls exceed the 1e-5 high-precision check. New CPU scores are reported separately "
              "from published historical scores; the complete control deltas are retained.", flush=True)

    new = []
    for source in SOURCES:
        for tag in NEW:
            for style in STYLES:
                row = master[source, tag, style]
                path = (args.new_assets / row["image"]).resolve()
                if not path.is_relative_to(args.new_assets):
                    raise ValueError(f"Unexpected image path: {path}")
                new.append(score(row, path))
        print(f"New LPIPS {len(new)}/960 ({source})", flush=True)
    output = args.output / "lpips_new960.csv"
    csv_file(output, new)
    values = defaultdict(list)
    for row in (*old.values(), *new):
        values[row["tag"]].append(float(row["lpips"]))
    result = dict(
        metric="LPIPS v0.1, AlexNet, lower distance is better", device="cpu", threads=torch.get_num_threads(),
        preprocessing="Original scorer's PIL RGB, native resolution, float32 in [0,1], normalize=True",
        packages={p: importlib.metadata.version(p) for p in ("lpips", "torch", "torchvision", "numpy", "Pillow")},
        python=platform.python_version(), machine=platform.machine(), scorer_inputs_sha256=PINNED,
        historical_protocol=receipt["protocol"], weights_sha256=weights, master_sha256=MASTER_SHA,
        script_sha256=sha(Path(__file__)), controls_csv_sha256=sha(controls_file), new_csv_sha256=sha(output),
        controls=dict(count=len(controls), unique_sources=len({r["source"] for r in controls}),
                      rates=len(OLD), styles=len(STYLES), absolute_tolerance=TOLERANCE,
                      all_within_tolerance=within_tolerance, maximum_absolute_difference=max(errors),
                      mean_absolute_difference=statistics.mean(errors), median_absolute_difference=statistics.median(errors),
                      mean_signed_difference=statistics.mean(r["difference"] for r in controls)),
        new_rows=len(new), new_sources=len(SOURCES), per_rate={
            k: dict(n=len(v), mean_lpips=statistics.mean(v), origin="archived" if k in OLD else "recomputed_cpu")
            for k, v in sorted(values.items())})
    path = args.output / "lpips_receipt.json"
    temp = path.with_suffix(".json.part")
    temp.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf-8")
    temp.replace(path)
    print(f"New predictions SHA-256 {result['new_csv_sha256']}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("old-repo", "master", "new-assets", "torch-hub", "output"):
        p.add_argument("--"+name, type=lambda path: Path(path).resolve(), required=True)
    run(p.parse_args())
