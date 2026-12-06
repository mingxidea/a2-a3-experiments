"""Run the original A3 CSD worker on eight Kodak24 rates, with the frozen 22-center bank."""

import argparse
from collections import Counter
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

import numpy as np
from scipy.stats import spearmanr

from fill_official_topiq import (FIELDS, INVENTORY_SHA, NEW, OLD, POINTS_SHA, SOURCES,
                                checked, digest, read_tables, save_csv, write_atomic)


ARCHIVE = "a2a3-008.zip"
ARCHIVE_SHA = "e965c61e09cd059bf13a27f6e6e8a88958809d9ba0d99f5f21ed7dd7f315b913"
CENTER_PATH = "results/codec-demo/centers.npz"
CENTER_SHA = "fd6dac4136f4348b75b0d95b7e230519a5820b172ff369a266c5418576dc8082"
WEIGHT_PATH = "work/models/preferences/csd-vit-l/pytorch_model.bin"
WEIGHT_SHA = "40e92fad63a361b8136100cd234c42d401ef9b34ff1748234318929ebcc7e7a1"
MODEL_REVISION = "5bc26a6fb0487f3f00a2a7313135103a005b1b67"
RECEIPT = "results/A3/kodak24-new10/evaluation/scores/csd.receipt.json"
METRIC_PROTOCOL = "1b37a69420ad53f14659caa32eeafe9f9bed391987c9f05d63fad276b2907f86"
ARTIFACTS = {"FILES.csv": "f41ca58c635342e3a309869b69a7cbad8bc9f3232e14f72cb3208e7e430c8699",
             "assets.json": "bfd9ec38acc17f96f9330adfb4672a16ab7a13f599832c2c75db65c3e1c0747f",
             RECEIPT: "1f1bb75a15659bebcede10116a1146a19aa9f02b9a0a9396fabe54b493cf3ede",
             "results/A3/kodak24-new10/evaluation/metric-provenance.json":
                 "ce38cf15fb156885a4c60de8b839989a2cd058e7de140613fc20f5acc6b0a49d",
             "preference_model/csd/fetch.py": "4456c115496b311d39489faccec0dd7e1cd42b68365fe6098d39a97e6e11d7d4"}
MODULES = {**SOURCES,
           "experiments/codec_demo/edition_style_eval.py": "4f1a1a696a76839831f468d5081a446dd39472738ac8eb7fdf3e20767c74db54",
           "experiments/codec_demo/measure_phase1.py": "56b775b88859a1f832d729c7502f2e9631100cf7c4c395be06d0fcbc1d6a8055",
           "experiments/kodak_style_routes/native22/wire.py": "0f2aaf931bb5b6aad9045261480ef779815b0403e69f62581d1a671017adec0c",
           "style_condition/encoders.py": "9bbe3ab61b3655e5eb2a81e08b9ca09b29ca9cd5198ede38be3b3a7221fc47ca",
           "style_condition/metrics.py": "ec3113cbaac5caa7729a269104dc393a39538f2fc93ab3ffd39c527520a128df",
           "preference_model/csd/model.py": "72a30bce488dca075cda0101520f947f65deca407413cfd915311c7151e565ca",
           "style_condition/__init__.py": "9d1cc40a8b6f343f9e529acfd1c53895ddf4245697a7ebdca58a76a954eeb475",
           "preference_model/__init__.py": "dd7066bf68b2b91e854ff0844df5f8a1b706ee5b48b9362f49485a68e5574f95",
           "preference_model/csd/__init__.py": "66392eb8caeedec8ffcc1da5470574fd0711f70ddaec63672ed1f30caa131d74"}
STYLES = ("3D_Chibi American_Cartoon Chinese_Ink Clay_Toy Fabric Ghibli Irasutoya Jojo LEGO Line Macaron "
          "Oil_Painting Origami Paper_Cutting Picasso Pixel Poly Pop_Art Rick_Morty Snoopy Van_Gogh Vector").split()


def stage_model(args, stage):
    for name, sha in ARTIFACTS.items():
        checked(args.repo / name, sha)
    with (args.repo / "FILES.csv").open(encoding="utf-8-sig", newline="") as f:
        entries = [r for r in csv.DictReader(f) if r["path"] == CENTER_PATH]
    archive = next(r for r in json.loads((args.repo / "assets.json").read_bytes()) if r["name"] == ARCHIVE)
    if entries != [dict(path=CENTER_PATH, bytes="73046", sha256=CENTER_SHA, asset=ARCHIVE)] or (
            archive["size"], archive["sha256"]) != (183165802, ARCHIVE_SHA):
        raise ValueError("Published prototype asset manifest differs")
    history = json.loads((args.repo / RECEIPT).read_bytes())
    provenance = json.loads((args.repo / "results/A3/kodak24-new10/evaluation/metric-provenance.json").read_bytes())
    if (provenance["frozen_receipts"]["csd"] != history or history["protocol"] != METRIC_PROTOCOL or
            sorted(history["weights_sha256"].values()) != sorted((WEIGHT_SHA, CENTER_SHA))):
        raise ValueError("Historical worker/prototype provenance differs")
    for name, expected in MODULES.items():
        p = stage / name
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(checked(args.repo / name, expected), p)
    p = stage / WEIGHT_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    if args.weight.stat().st_size != 2438228893:
        raise ValueError("CSD weight size differs")
    p.symlink_to(checked(args.weight, WEIGHT_SHA))
    cp = stage / CENTER_PATH
    cp.parent.mkdir(parents=True, exist_ok=True)
    if args.prototype_archive:
        with ZipFile(checked(args.prototype_archive, ARCHIVE_SHA)) as z:
            info = z.getinfo(CENTER_PATH)
            if info.file_size != 73046:
                raise ValueError("Prototype size differs from published file manifest")
            cp.write_bytes(z.read(info))
    else:
        cp.symlink_to(checked(args.centers, CENTER_SHA))
    with np.load(checked(cp, CENTER_SHA), allow_pickle=False) as bank:
        if set(bank.files) != set(STYLES):
            raise ValueError("Expected the original 22 named prototypes")
        mat = np.stack([bank[s] for s in STYLES])
    norms = np.linalg.norm(mat, axis=1)
    if mat.shape != (22, 768) or not np.isfinite(mat).all() or not np.allclose(norms, 1):
        raise ValueError("Expected a unit-normalized 22 by 768 prototype bank")
    return dict(names=STYLES, shape=list(mat.shape), dtype=str(mat.dtype),
                norm_min=float(norms.min()), norm_max=float(norms.max()))


def pairs(args, rows, old):
    refs = {r["reference_sha256"]: r["reference"] for r in rows if r["tag"] in NEW}
    ref_paths = {s: checked((args.new_assets / n).resolve(strict=True), s) for s, n in refs.items()}
    if len(ref_paths) != 24 or len({r["image_sha256"] for r in rows}) != 1920:
        raise ValueError("Expected 24 source PNGs and 1,920 distinct output PNGs")
    result = {}
    for r in rows:
        if r["tag"] in OLD:
            root, name = args.old_assets or args.repo, old[r["id"]]["image"]
        else:
            root, name = args.new_assets, r["image"]
        p = (root / name).resolve(strict=True)
        ref = ref_paths[r["reference_sha256"]]
        if not p.is_relative_to(root) or not ref.is_relative_to(args.new_assets):
            raise ValueError(f"Wrong asset root: {r['id']}")
        result[r["id"]] = dict(id=r["id"], style=r["style"], image=str(checked(p, r["image_sha256"])),
                               image_sha256=r["image_sha256"], reference=str(ref), reference_sha256=r["reference_sha256"])
    return result


def worker(stage, workspace, items, env):
    workspace.mkdir(exist_ok=True, parents=True)
    plan = workspace / "inventory.json"
    write_atomic(plan, json.dumps(items, ensure_ascii=False))
    subprocess.run([sys.executable, str(stage / "results/A3/rd-k32768/score.py"), "--worker", "csd",
                    "--input", str(plan), "--workspace", str(workspace), "--torch-hub", str(stage / "hub")],
                   env=env, check=True, stdout=subprocess.DEVNULL)
    directory = workspace / "scores"
    rec = json.loads((directory / "csd.receipt.json").read_bytes())
    vals = json.loads((directory / "csd.current.json").read_bytes())
    if (rec["metric"] != "csd" or rec["protocol"] != METRIC_PROTOCOL or rec["inventory_sha256"] != digest(plan)
            or sorted(rec["weights_sha256"].values()) != sorted((WEIGHT_SHA, CENTER_SHA))
            or rec["scored"] != len(items) or rec["missing"] or len(vals) != len(items)):
        raise RuntimeError("A3 worker returned an unexpected CSD protocol, count or file hash")
    for r in vals:
        if (set(r) != {"csd", "target_rank"} or not math.isfinite(r["csd"]) or not -1.000001 <= r["csd"] <= 1.000001
                or type(r["target_rank"]) is not int or not 1 <= r["target_rank"] <= 22):
            raise ValueError("Invalid cosine/rank from the original worker")
    rec["weights_sha256"] = {Path(k).name: sha for k, sha in rec["weights_sha256"].items()}
    return {r["id"]: v for r, v in zip(items, vals, strict=True)}, rec


def score_row(r, value, old):
    score, rank = value["csd"], value["target_rank"]
    prev = old.get(r["id"])
    ref_score = float(prev["csd"]) if prev else None
    ref_rank = int(prev["target_rank"]) if prev else None
    return {**{k: r[k] for k in FIELDS}, "csd_cpu": score, "target_rank_cpu": rank,
            "csd_historical": ref_score, "target_rank_historical": ref_rank,
            "csd_cpu_minus_historical": score-ref_score if prev else None,
            "rank_cpu_minus_historical": rank-ref_rank if prev else None}


def agreement(rows):
    d = np.array([r["csd_cpu_minus_historical"] for r in rows])
    rank_abs = [abs(r["rank_cpu_minus_historical"]) for r in rows]
    return dict(n=len(rows), mean_signed=float(d.mean()), mean_absolute=float(np.abs(d).mean()),
                p95_absolute=float(np.quantile(np.abs(d), .95)), max_absolute=float(np.abs(d).max()),
                spearman=float(spearmanr([r["csd_cpu"] for r in rows], [r["csd_historical"] for r in rows]).statistic),
                same_target_rank=rank_abs.count(0), max_rank_difference=max(rank_abs),
                top1_changes=sum((r["target_rank_cpu"] == 1) != (r["target_rank_historical"] == 1) for r in rows))


def run(args):
    started = time.monotonic()
    rows, old = read_tables(args)
    inputs = pairs(args, rows, old)
    source_names, styles = sorted({r["source"] for r in rows}), sorted({r["style"] for r in rows})
    selected = [f"{source_names[(10*i+j) % 24]}-{tag}/{style}"
                for i, tag in enumerate(sorted(OLD)) for j, style in enumerate(styles)]
    with TemporaryDirectory(prefix="a4-csd-worker-") as td:
        stage = Path(td)
        bank = stage_model(args, stage)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1",
                   USE_TF="0", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                   MKL_NUM_THREADS="2", CODEC_PROJECT_ROOT=str(stage), HF_HOME=str(stage / "hf"))
        check_cpu = "import torch; assert not torch.cuda.is_available()"
        subprocess.run([sys.executable, "-c", check_cpu], env=env, check=True)
        runtime = dict(platform=platform.platform(), python=platform.python_version(), device="cpu", precision="float32",
                       per_image_batch=1, torch_threads=2, packages={k: importlib.metadata.version(k)
                       for k in ("torch", "torchvision", "numpy", "Pillow", "scipy")})
        ctl, cold_receipt = worker(stage, stage / "cold-controls", [inputs[k] for k in selected], env)
        if cold_receipt["inferences"] != 40:
            raise RuntimeError("Old-rate controls must be cold inferences")
        controls = [score_row(r, ctl[r["id"]], old) for r in rows if r["id"] in ctl]
        ctl_path = args.output / "csd_controls.csv"
        save_csv(ctl_path, controls)
        info = agreement(controls)
        print(f"Cold 40 controls: {json.dumps(info, sort_keys=True)}", flush=True)
        key = hashlib.sha256(json.dumps([METRIC_PROTOCOL, MODULES, runtime], sort_keys=True).encode()).hexdigest()
        cache = args.cache / key
        cache.mkdir(parents=True, exist_ok=True)
        full, runs = {}, {}
        with (cache / ".lock").open("ab") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            for tag in sorted(OLD | NEW):
                items = [inputs[r["id"]] for r in rows if r["tag"] == tag]
                values, runs[tag] = worker(stage, cache / tag, items, env)
                full.update(values)
                print(f"{tag} complete: {len(full)}/1920; {time.monotonic()-started:.1f}s", flush=True)
        if any(full[k] != v for k, v in ctl.items()):
            raise RuntimeError("A cold control changed between separate official CPU workers")
    table = [score_row(r, full[r["id"]], old) for r in rows]
    path = args.output / "csd_eight_rates.csv"
    save_csv(path, table)
    per_rate = {}
    for tag in sorted(OLD | NEW):
        subset = [r for r in table if r["tag"] == tag]
        per_rate[tag] = dict(n=len(subset), csd_mean=float(np.mean([r["csd_cpu"] for r in subset])),
                             average_target_rank=float(np.mean([r["target_rank_cpu"] for r in subset])),
                             rank_histogram=dict(Counter(r["target_rank_cpu"] for r in subset)),
                             top1=sum(r["target_rank_cpu"] == 1 for r in subset))
    report = dict(metric="CSD ViT-L/14 target style cosine and strict rank among 22 project prototypes",
                  historical_protocol=METRIC_PROTOCOL, revision="cf686308fca429bbd9e042c56f3af7f981dcfe65",
                  architecture="24 ViT blocks / 1024 width / 14 pixel patch; 768-dimensional style projection",
                  preprocess="Pillow RGB, torchvision Resize(224) bicubic preserving ratio, center crop 224, ToTensor, "
                             "Normalize((.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711)); "
                             "unit-normalized style vector dotted with each unit center",
                  target_rank_definition="1 + count(similarity > target_similarity) among all 22 centers, ties share rank",
                  inputs="style from archive, candidate PNG to network; reference PNG SHA retained for pairing",
                  inventory_sha256=INVENTORY_SHA, historical_technical_table_sha256=POINTS_SHA,
                  model=dict(id="tomg-group-umd/CSD-ViT-L", revision=MODEL_REVISION, bytes=2438228893, sha256=WEIGHT_SHA,
                             source=f"https://huggingface.co/tomg-group-umd/CSD-ViT-L/resolve/{MODEL_REVISION}/pytorch_model.bin"),
                  centers=dict(**bank, archive=ARCHIVE, archive_sha256=ARCHIVE_SHA, path=CENTER_PATH,
                               sha256=CENTER_SHA, bytes=73046,
                               source=f"https://github.com/mingxidea/a2-a3-experiments/releases/download/a2-a3-20261202/{ARCHIVE}"),
                  modules_sha256=MODULES, archives_sha256=ARTIFACTS,
                  scorer_sha256=digest(Path(__file__)), runtime=runtime, worker_sessions=runs,
                  cold_control_worker=cold_receipt, cold_control_agreement=info,
                  old_960_agreement=agreement([r for r in table if r["tag"] in OLD]), per_rate=per_rate,
                  verified_outputs=1920, verified_references=24, cold_control_repeats_exact=len(controls),
                  a2_original_control_criterion=dict(csd_absolute_tolerance=.002, rank_must_match=True,
                      satisfied_for_all_40=info["max_absolute"] < .002 and info["same_target_rank"] == len(controls)),
                  elapsed_seconds=time.monotonic()-started,
                  outputs_sha256={f.name: digest(f) for f in (path, ctl_path)})
    write_atomic(args.output / "csd_receipt.json", json.dumps(report, sort_keys=True, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report["old_960_agreement"], sort_keys=True), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "inventory", "new-assets", "weight", "output", "cache"):
        p.add_argument("--" + name, type=Path, required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--centers", type=Path)
    g.add_argument("--prototype-archive", type=Path)
    p.add_argument("--old-assets", type=Path)
    args = p.parse_args()
    for name in ("repo", "inventory", "new_assets", "weight", "prototype_archive", "centers", "old_assets"):
        if getattr(args, name):
            setattr(args, name, getattr(args, name).resolve(strict=True))
    args.output.mkdir(parents=True, exist_ok=True)
    run(args)
