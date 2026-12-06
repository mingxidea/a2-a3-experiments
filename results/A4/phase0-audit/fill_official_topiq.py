"""Score all eight Kodak24 rates on one CPU runtime and compare the four archived rates."""

import argparse
from collections import Counter
import csv
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time


OLD = {"R020", "R055", "R120", "R160"}
NEW = {"R015", "R035", "R080", "R220"}
WEIGHT = "9a73138beb3748dd6a83365610ac88fa1cd53225342c77fc9ed44a3be461354c"
PROTOCOL = "e43cc01764c344973fd73b16eea74400125b86323812a8c752c43bf8f8754f9b"
SOURCES = {"results/A3/rd-k32768/score.py": "0fefbaaeae26e6d99419f084402c7481ab3212d7c3e877c0b50c910786bc7fa9",
           "experiments/codec_demo/fr_supplement.py": "f1bd6da24bd68edad2a0d4eb42ae6c721d62201eebe0e312348bf9abc2eb1474",
           "experiments/codec_demo/evaluate.py": "16c66d4973e3988b14e5c9b41e55a75237b778a1de44bc41ca1efee1029dbecf"}
POINTS = "results/A3/kodak24-new10/a3_kodak24_points.csv"
POINTS_SHA = "194db7a3a3417344729019aa6ad5151642c3a45f432c9fbdcbedf83a10653b1b"
INVENTORY_SHA = "2c6b7faf90fb852b8e93400d916e8a1fd4f816c1a10e86f09b4fc12892bd1bbd"
FIELDS = ("id", "source", "style", "tag", "asset_set", "image_sha256", "reference_sha256")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Pinned SHA-256 differs: {path}")
    return path


def write_atomic(path, content):
    with NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(content)
            handle.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def save_csv(path, rows):
    buf = io.StringIO(newline="")
    out = csv.DictWriter(buf, fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
    write_atomic(path, buf.getvalue())


def read_tables(args):
    with checked(args.inventory, INVENTORY_SHA).open(encoding="utf-8-sig", newline="") as s:
        rows = list(csv.DictReader(s))
    with checked(args.repo / POINTS, POINTS_SHA).open(encoding="utf-8-sig", newline="") as s:
        old = {f"{r['source']}-{r['tag']}/{r['style']}": r for r in csv.DictReader(s)}
    counts = Counter(r["tag"] for r in rows)
    if counts != {tag: 240 for tag in OLD | NEW} or len(set(r["id"] for r in rows)) != 1920 or len(old) != 960:
        raise ValueError("The pinned Kodak24 rosters do not cover eight distinct 240-image rates")
    for row in rows:
        if row["tag"] in OLD:
            ref = old[row["id"]]
            if any(row[k] != ref[k] for k in ("image_sha256", "reference_sha256")) or not math.isfinite(float(ref["topiq_nr"])):
                raise ValueError(f"Old image or official score mismatch: {row['id']}")
    return rows, old


def worker(rows, asset_root, stage, cache, env, reference_root=None):
    cache.mkdir(parents=True, exist_ok=True)
    inventory = []
    for row in rows:
        record = {k: row[k] for k in ("id", "style", "image_sha256", "reference_sha256")}
        for role in ("image", "reference"):
            root = reference_root if role == "reference" and reference_root is not None else asset_root
            path = (root / row[role]).resolve(strict=True)
            if not path.is_relative_to(root):
                raise ValueError(f"Path leaves image root: {path}")
            record[role] = str(path)
        inventory.append(record)
    plan = stage / "inventory.json"
    plan.write_text(json.dumps(inventory), encoding="utf-8")
    script = stage / "results/A3/rd-k32768/score.py"
    subprocess.run([sys.executable, str(script), "--worker", "topiq_nr", "--input", str(plan),
                    "--workspace", str(cache), "--torch-hub", str(stage / "torch-hub")], check=True, env=env)
    root = cache / "scores"
    values = json.loads((root / "topiq_nr.current.json").read_bytes())
    receipt = json.loads((root / "topiq_nr.receipt.json").read_bytes())
    if (receipt["metric"] != "topiq_nr" or receipt["protocol"] != PROTOCOL or receipt["scored"] != len(rows)
            or receipt["missing"] != 0 or list(receipt["weights_sha256"].values()) != [WEIGHT]
            or receipt["inventory_sha256"] != digest(plan) or len(values) != len(rows)
            or any(not math.isfinite(r["topiq_nr"]) for r in values)):
        raise RuntimeError("Historical TOPIQ-NR worker returned incomplete scores or a different protocol")
    return {row["id"]: v["topiq_nr"] for row, v in zip(rows, values, strict=True)}, receipt


def run(args):
    rows, old = read_tables(args)
    controls, additions = [], [r for r in rows if r["tag"] in NEW]
    # The released new-rate package carries the identical 24 original references.
    refs = {r["reference_sha256"]: r["reference"] for r in additions}
    for tag in sorted(OLD):
        for name, style in (("kodim01", "Vector"), ("kodim04", "Ghibli")):
            key = f"{name}-{tag}/{style}"
            controls.append(dict(old[key], id=key, reference=refs[old[key]["reference_sha256"]]))
    t0 = time.monotonic()
    with TemporaryDirectory(prefix="a4-official-topiq-") as temp:
        stage = Path(temp)
        for name, sha in SOURCES.items():
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(checked(args.repo / name, sha), stage / name)
        weight = stage / "work/topiq/weights/cfanet_nr_koniq_res50-9a73138b.pth"
        weight.parent.mkdir(parents=True)
        weight.symlink_to(checked(args.weights.resolve(strict=True), WEIGHT))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1",
                   CODEC_PROJECT_ROOT=str(stage), PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2",
                   OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", USE_TF="0")
        probe = ("import importlib.metadata as m,json,platform,torch; assert not torch.cuda.is_available(); "
                 "print(json.dumps(dict(machine=platform.machine(),system=platform.system(),device='cpu',"
                 "packages={p:m.version(p) for p in ('torch','torchvision','pyiqa','timm','Pillow','numpy')})))")
        runtime = json.loads(subprocess.check_output([sys.executable, "-c", probe], env=env))
        actual, control_receipt = worker(controls, args.old_assets or args.repo, stage, stage / "controls", env,
                                         reference_root=args.new_assets)
        checks = [dict(id=r["id"], image_sha256=r["image_sha256"], reference_sha256=r["reference_sha256"],
                       historical=float(r["topiq_nr"]), reproduced=actual[r["id"]],
                       absolute_delta=abs(actual[r["id"]] - float(r["topiq_nr"]))) for r in controls]
        save_csv(args.output / "official_topiq_nr_controls.csv", checks)
        worst = max(r["absolute_delta"] for r in checks)
        print(f"Fresh historical controls {len(checks)}; maximum absolute error {worst:.8g}", flush=True)
        if control_receipt["inferences"] != len(checks):
            raise RuntimeError("Fresh old-image controls were not all evaluated")
        key = hashlib.sha256(json.dumps(runtime, sort_keys=True).encode()).hexdigest()
        cache = args.cache / key
        cache.mkdir(parents=True, exist_ok=True)
        with (cache / ".lock").open("ab") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            new, new_receipt = worker(additions, args.new_assets, stage, cache / "new", env)
            original = [dict(old[r["id"]], id=r["id"], reference=refs[r["reference_sha256"]])
                        for r in rows if r["tag"] in OLD]
            rescored, old_receipt = worker(original, args.old_assets or args.repo, stage, cache / "old", env,
                                           reference_root=args.new_assets)
            if any(rescored[k] != v for k, v in actual.items()):
                raise RuntimeError("Repeat CPU scores differ for identical control pixels")
    combined = []
    for row in rows:
        history = row["tag"] in OLD
        historical = float(old[row["id"]]["topiq_nr"]) if history else None
        cpu = rescored[row["id"]] if history else new[row["id"]]
        combined.append({**{k: row[k] for k in FIELDS}, "topiq_nr": cpu,
                         "historical_topiq_nr": historical,
                         "cpu_minus_historical": cpu-historical if history else None})
    scores = args.output / "official_topiq_nr_8rate.csv"
    save_csv(scores, combined)
    import numpy as np
    from scipy.stats import spearmanr
    prior = [r for r in combined if r["tag"] in OLD]
    delta = np.array([r["cpu_minus_historical"] for r in prior])
    agreement = dict(n=len(prior), within_initial_tolerance=int(np.sum(np.abs(delta) <= 2e-5)),
                     mean_signed=float(delta.mean()), mean_absolute=float(np.abs(delta).mean()),
                     median_absolute=float(np.median(np.abs(delta))), p95_absolute=float(np.quantile(np.abs(delta), .95)),
                     max_absolute=float(np.abs(delta).max()), rmse=float(np.sqrt(np.mean(delta**2))),
                     spearman=float(spearmanr([r["topiq_nr"] for r in prior], [r["historical_topiq_nr"] for r in prior]).statistic))
    report = dict(revision="cf686308fca429bbd9e042c56f3af7f981dcfe65", model="official TOPIQ-NR KonIQ ResNet50",
                  runtime=runtime, historical_protocol=PROTOCOL, worker_sources_sha256=SOURCES,
                  inventory_sha256=INVENTORY_SHA, historical_technical_table_sha256=POINTS_SHA, weights_sha256=WEIGHT,
                  controls=control_receipt, historical_control_max_abs_error=worst, control_tolerance=2e-5,
                  close_reproduction_in_8_controls=worst <= 2e-5, historical_960_agreement=agreement,
                  old_images=old_receipt, new_images=new_receipt, outputs_sha256={p.name: digest(p) for p in
                      (scores, args.output / "official_topiq_nr_controls.csv")}, elapsed_seconds=time.monotonic()-t0)
    write_atomic(args.output / "official_topiq_nr_receipt.json", json.dumps(report, sort_keys=True, indent=2)+"\n")
    print(f"Verified eight rates: {len(combined)} scores, {len(new)} newly covered image IDs", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("repo", "inventory", "new-assets", "weights", "output", "cache"):
        p.add_argument("--" + n, type=Path, required=True)
    p.add_argument("--old-assets", type=Path, help="Original rate PNG root; defaults to the pinned checkout")
    args = p.parse_args()
    for n in ("repo", "inventory", "new_assets", "weights", "old_assets"):
        if getattr(args, n):
            setattr(args, n, getattr(args, n).resolve(strict=True))
    args.output.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
