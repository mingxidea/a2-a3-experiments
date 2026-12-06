"""Score frozen DINOv2-Base/14 CLS and aligned patch features on released Kodak24 pixels."""

import argparse
from collections import Counter, defaultdict
import csv
import fcntl
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
from PIL import Image
from scipy.stats import spearmanr
import torch

from fill_official_topiq import (FIELDS, INVENTORY_SHA, NEW, OLD, POINTS_SHA, SOURCES,
                                checked, digest, read_tables, save_csv, write_atomic)

FEATURE_FILE = Path(__file__).resolve().parents[1] / "phase1-topiq-r03/fr_r03_features.py"
FEATURE_SHA = "e311c732d41e3871ce94ffa96ee0f3bebeea2c1d3555b9bfebdd82a7d30d4f01"
HISTORICAL_WORKER = "results/A3/rd-k32768/score.py"
HISTORICAL_RECEIPT = "results/A3/kodak24-new10/evaluation/scores/dinov2.receipt.json"
RECEIPT_SHA = "5d1037f39ce4b09895cb17efa64bc289621747989377b73f05bbeecd47684911"
CLS_CSV_SHA = "3e338ab2096f4af69482b8a9a3decf60973a2976501ca904286c906f2c20b9ad"
NEW_RECEIPT_SHA = "7734c9c964a14ddac5bef9452d3b8c97e2bdfd5599d3e6738a623b9267672c72"
REVISION_SHA = "41584b74f6dc492e92b9a230064ea79846b890aa8e748e2c0bcc6a281d3d4321"
PAIR_METRICS = ("dino_cls", "dino_patch4x4_mean", "dino_patch_p20", "dino_mix")
CELLS = tuple(f"dino_patch4x4_r{y}c{x}" for y in range(1, 5) for x in range(1, 5))
OUTPUT_FIELDS = (*FIELDS, *PAIR_METRICS, "dino_cls_historical", "dino_cls_cpu_minus_historical", *CELLS)
TOL = 2e-5


def json_text(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False, separators=(",", ":"))


def hash_json(value):
    return hashlib.sha256(json_text(value).encode()).hexdigest()


def asset(root, name):
    p = (root / name).resolve(strict=True)
    if not p.is_relative_to(root):
        raise ValueError(f"Image outside declared asset root: {name}")
    return p


def rgb_checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Image SHA-256 differs: {path}")
    with Image.open(io.BytesIO(data)) as img:
        if img.format != "PNG" or img.getexif().get(274, 1) != 1:
            raise ValueError(f"Expected an upright archived PNG: {path}")
        return img.convert("RGB")


def roster(args):
    rows, old = read_tables(args)
    cls_root = args.inventory.parent / "evaluation/dinov2"
    with checked(cls_root / "dinov2_scores.csv", CLS_CSV_SHA).open(encoding="utf-8-sig", newline="") as f:
        archived = {r["id"]: r for r in csv.DictReader(f)}
    if len(archived) != len(rows):
        raise ValueError("Archived DINOv2 CSV does not match the eight-rate roster")
    receipt = json.loads(checked(args.repo / HISTORICAL_RECEIPT, RECEIPT_SHA).read_bytes())
    new_receipt = json.loads(checked(cls_root / "scores/dinov2.receipt.json", NEW_RECEIPT_SHA).read_bytes())
    def model_hashes(report):
        return {p.replace(chr(92), "/").rsplit("/", 1)[-1]: v for p, v in report["weights_sha256"].items()}
    weights = model_hashes(receipt)
    if weights != model_hashes(new_receipt) or receipt["protocol"] != new_receipt["protocol"]:
        raise ValueError("Archived protocols or teacher files differ")
    checked(args.repo / HISTORICAL_WORKER, SOURCES[HISTORICAL_WORKER])
    refs = {r["reference_sha256"]: asset(args.new_assets, r["reference"]) for r in rows if r["tag"] in NEW}
    by_source = defaultdict(list)
    for r in rows:
        a = archived[r["id"]]
        if any(a[k] != r[k] for k in ("source", "style", "tag", "image_sha256", "reference_sha256", "dinov2")):
            raise ValueError(f"Archived DINOv2 score or pair differs: {r['id']}")
        if r["tag"] in OLD:
            h = old[r["id"]]
            if float(h["dinov2"]) != float(a["dinov2"]):
                raise ValueError(f"Old technical table CLS differs: {r['id']}")
            p = asset(args.old_assets or args.repo, h["image"])
        else:
            p = asset(args.new_assets, r["image"])
        by_source[r["source"]].append((r, p, refs[r["reference_sha256"]]))
    if len(refs) != 24 or len(by_source) != 24 or len({r["image_sha256"] for r in rows}) != 1920:
        raise ValueError("Expected exactly 24 original references and 1920 distinct reconstructed PNGs")
    for group in by_source.values():
        if (len({r["reference_sha256"] for r, _, _ in group}) != 1 or
                Counter(r["tag"] for r, _, _ in group) != {t: 10 for t in OLD | NEW}):
            raise ValueError("Incomplete source group")
    return rows, by_source, weights, receipt["protocol"]


@torch.inference_mode()
def score_group(group, processor, model, embed, pair, batch_size, control_at):
    first, _, ref_path = group[0]
    ref = rgb_checked(ref_path, first["reference_sha256"])
    def pixels(imgs):
        x = processor(images=imgs, return_tensors="pt")["pixel_values"]
        if x.dtype != torch.float32 or x.shape[1:] != (3, 224, 224):
            raise RuntimeError("Unexpected official processor output")
        return x
    ref_embed = embed(model, pixels([ref]))
    if ref_embed[1].shape[-2:] != (16, 16) or ref_embed[2].shape[-2:] != (4, 4):
        raise ValueError("Unexpected native or pooled patch lattice")
    self_min = min(float(v.min()) for v in pair(ref_embed, ref_embed).values())
    if abs(self_min - 1.) > TOL:
        raise RuntimeError("Identity control failed")
    output, control = [], {}
    for start in range(0, len(group), batch_size):
        items = group[start:start + batch_size]
        images = [rgb_checked(path, r["image_sha256"]) for r, path, _ in items]
        features = embed(model, pixels(images))
        scores = pair(features, ref_embed)
        cells = (features[2] * ref_embed[2]).sum(1).clamp(-1, 1).flatten(1)
        if not torch.equal(cells.mean(1), scores["dino_patch4x4_mean"]):
            raise RuntimeError("Mean does not match the 16 reported spatial cosines")
        if start <= control_at < start + len(items):
            # Independently replay A3's concatenated [candidate, reference] forward and raw CLS cosine.
            i = control_at - start
            r = items[i][0]
            cls = model(pixel_values=pixels([images[i], ref])).last_hidden_state[:, 0]
            direct = float(torch.nn.functional.cosine_similarity(cls[:1], cls[1:]).item())
            batched = float(scores["dino_cls"][i])
            if abs(direct - batched) > TOL:
                raise RuntimeError(f"Separate-reference and joint CPU CLS differ on {r['id']}")
            control = dict(id=r["id"], tag=r["tag"], style=r["style"], single_group_cls=batched,
                           original_joint_cls=direct, archived_cls=float(r["dinov2"]), identity_min=self_min)
        for i, (r, _, _) in enumerate(items):
            record = {k: r[k] for k in FIELDS}
            historical = float(r["dinov2"])
            record.update({m: float(scores[m][i]) for m in PAIR_METRICS})
            record.update(dino_cls_historical=historical, dino_cls_cpu_minus_historical=record["dino_cls"]-historical)
            record.update(dict(zip(CELLS, cells[i].tolist(), strict=True)))
            output.append(record)
    return dict(rows=output, control=control)


def verify_group(data, group, control_at):
    for row, (input_row, _, _) in zip(data["rows"], group, strict=True):
        if (any(row[k] != input_row[k] for k in FIELDS) or row["dino_cls_historical"] != float(input_row["dinov2"]) or
                any(not math.isfinite(row[k]) or not -1 <= row[k] <= 1 for k in (*PAIR_METRICS, *CELLS)) or
                abs(sum(row[k] for k in CELLS)/16 - row["dino_patch4x4_mean"]) > 1e-6 or
                abs(.5*row["dino_cls"] + .35*row["dino_patch4x4_mean"] + .15*row["dino_patch_p20"] - row["dino_mix"]) > 1e-6):
            raise ValueError(f"Inconsistent source group scores: {input_row['id']}")
    c = data["control"]
    if (c["id"] != group[control_at][0]["id"] or abs(c["original_joint_cls"] - c["single_group_cls"]) > TOL or
            abs(c["identity_min"] - 1) > TOL):
        raise ValueError("Source CPU replay/identity control differs")


def compare(rows):
    a = np.asarray([r["dino_cls_historical"] for r in rows])
    b = np.asarray([r["dino_cls"] for r in rows])
    d = b - a
    return dict(n=len(d), mean_signed=float(d.mean()), mean_absolute=float(np.abs(d).mean()),
                p95_absolute=float(np.quantile(np.abs(d), .95)), max_absolute=float(np.abs(d).max()),
                rmse=float(np.sqrt(np.mean(d*d))), within_2e_5=int(np.sum(np.abs(d) <= TOL)),
                pearson=float(np.corrcoef(a, b)[0, 1]), spearman=float(spearmanr(a, b).statistic))


def run(args):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_TF="0")
    os.environ.setdefault("HF_HOME", str(args.cache / "hf-offline"))
    checked(FEATURE_FILE, FEATURE_SHA)
    sys.path.insert(0, str(FEATURE_FILE.parent))
    from fr_r03_features import load_teacher, teacher_embeddings, teacher_pair
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.monotonic()
    rows, groups, weights, hist_protocol = roster(args)
    processor, model, model_files = load_teacher(args.teacher, {"dinov2_sha256": {**weights, "REVISION": REVISION_SHA}}, "cpu")
    if model.training or any(p.requires_grad or p.device.type != "cpu" or p.dtype != torch.float32 for p in model.parameters()):
        raise RuntimeError("The audited teacher must be frozen, float32 and on the CPU")
    protocol = dict(architecture="frozen DINOv2-Base/14", parameters=sum(p.numel() for p in model.parameters()),
                    model_files_sha256=model_files, processor=json.loads((args.teacher / "preprocessor_config.json").read_bytes()),
                    historical_protocol=hist_protocol, historical_a3_worker_sha256=SOURCES[HISTORICAL_WORKER],
                    reference_and_decoded_pngs="byte-level SHA-256, Pillow RGB, original orientation",
                    normalized_features="last_hidden_state; L2 CLS, L2 native patches, area-pool raw patches then L2 for 4x4",
                    pair_scores="corresponding cell cosine; patch_p20 is native 16x16 quantile with linear interpolation; "
                                "mix=.5*CLS+.35*grid4_mean+.15*native_p20; 1-based row and column",
                    historical_receipts_sha256=dict(old=RECEIPT_SHA, new=NEW_RECEIPT_SHA),
                    eight_rate_inventory_sha256=INVENTORY_SHA, eight_rate_archived_cls_sha256=CLS_CSV_SHA,
                    a3_technical_table_sha256=POINTS_SHA, teacher_helpers_sha256=FEATURE_SHA,
                    scorer_sha256=digest(Path(__file__)), roster_helper_sha256=digest(Path(__file__).with_name("fill_official_topiq.py")),
                    runtime=dict(system=platform.platform(), device="cpu", dtype="float32", deterministic=True,
                                 interop_threads=1, threads=args.threads, batch_size=args.batch_size,
                                 packages={p: importlib.metadata.version(p) for p in
                                           ("torch", "torchvision", "transformers", "safetensors", "Pillow", "numpy", "scipy")}))
    key = hash_json(protocol)
    cache = args.cache / key
    cache.mkdir(parents=True, exist_ok=True)
    outputs, controls = {}, []
    with (cache / ".lock").open("ab") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        for ix, (source, group) in enumerate(sorted(groups.items())):
            # On the SHA-pinned roster this spans all eight rates and ten styles across 24 source controls.
            control_at = 11 * ix % len(group)
            path = cache / f"{source}.json"
            if path.exists():
                saved = json.loads(path.read_bytes())
                data = saved["data"]
                if saved["protocol"] != key or hash_json(data) != saved["data_sha256"]:
                    raise ValueError(f"Source cache/protocol SHA differs: {source}")
                for r, p, _ in group:
                    checked(p, r["image_sha256"])
                checked(group[0][2], group[0][0]["reference_sha256"])
            else:
                data = score_group(group, processor, model, teacher_embeddings, teacher_pair, args.batch_size, control_at)
                verify_group(data, group, control_at)
                write_atomic(path, json_text(dict(protocol=key, data_sha256=hash_json(data), data=data)) + "\n")
            verify_group(data, group, control_at)
            controls.append(data["control"])
            outputs.update({r["id"]: r for r in data["rows"]})
            print(f"{source} complete, {len(outputs)}/1920, {time.monotonic()-started:.1f}s", flush=True)
    if Counter(c["tag"] for c in controls) != {t: 3 for t in OLD | NEW} or len({c["style"] for c in controls}) != 10:
        raise RuntimeError("Direct controls must span every rate and every style")
    merged = [{field: outputs[r["id"]][field] for field in OUTPUT_FIELDS} for r in rows]
    scores = args.output / "dino_spatial_eight_rates.csv"
    save_csv(scores, merged)
    by_rate = {}
    for tag in sorted(OLD | NEW):
        subset = [r for r in merged if r["tag"] == tag]
        by_rate[tag] = dict(n=len(subset), means={m: float(np.mean([r[m] for r in subset])) for m in PAIR_METRICS},
                            cls_agreement=compare(subset))
    report = dict(protocol=protocol, protocol_sha256=key, outputs_sha256={scores.name: digest(scores)},
                  verified_outputs=len(outputs), verified_references=len(groups), per_rate=by_rate,
                  cls_agreement_eight_rates=compare(merged),
                  cls_agreement_archived_rates=compare([r for r in merged if r["tag"] in OLD]),
                  cls_agreement_added_rates=compare([r for r in merged if r["tag"] in NEW]),
                  controls=controls, direct_replay_abs_tolerance=TOL,
                  max_joint_vs_batched_cls_absolute=max(abs(c["single_group_cls"]-c["original_joint_cls"]) for c in controls),
                  minimum_identity_similarity=min(c["identity_min"] for c in controls), elapsed_seconds=time.monotonic()-started)
    write_atomic(args.output / "dino_spatial_receipt.json", json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(report["cls_agreement_eight_rates"], sort_keys=True), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "inventory", "new-assets", "teacher", "output", "cache"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--old-assets", type=Path)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()
    if min(args.threads, args.batch_size) < 1:
        p.error("threads and batch-size must be positive")
    for n in ("repo", "inventory", "new_assets", "teacher", "old_assets"):
        if getattr(args, n):
            setattr(args, n, getattr(args, n).resolve(strict=True))
    args.output.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    run(args)
