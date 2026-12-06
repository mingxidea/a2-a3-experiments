"""Extract frozen F0/F1 pair features and optional pinned DINOv2 spatial teachers, one split per run."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import sys
from tempfile import NamedTemporaryFile
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from r03_model import WEIGHTS, checked_weight
from restore_assets import MANIFEST_SHA


LEVELS = ("stem", "layer1", "layer2", "layer3", "layer4")
ARCHIVED = ("matched", "mismatched", "degraded")
GEOMETRY = {"train": ("crop85", "crop70", "crop50", "shift10", "swap25", "erase25"), "dev": ("crop80",)}
GRID2 = tuple(f"grid2_{y}{x}" for y in range(2) for x in range(2))
F0_NAMES = [f"{level}.{name}" for level in LEVELS for name in ("spatial_mean", "spatial_std", "global_cos", *GRID2)]
F1_NAMES = [name for name in F0_NAMES if not name.endswith("global_cos")]
for _level in LEVELS[2:]:
    _extra = [f"grid4_{y}{x}" for y in range(4) for x in range(4)]
    _extra += ["spatial_p10", "spatial_p25", "spatial_min"] + [f"quadrant{i}_p10" for i in range(4)]
    _extra += [f"{edge}_{area}" for edge in ("sobel_xy", "laplacian")
               for area in ("full", "quad0", "quad1", "quad2", "quad3")]
    F1_NAMES.extend(f"{_level}.{name}" for name in _extra)


def sha_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def atomic(path, write):
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as handle:
        temp = Path(handle.name)
        try:
            write(handle)
            handle.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def save_json(path, obj):
    atomic(path, lambda handle: handle.write((canonical(obj) + "\n").encode()))


def split_quads(x):
    return [quarter for half in x.tensor_split(2, dim=-2) for quarter in half.tensor_split(2, dim=-1)]


def edge_maps(feature):
    # RMS activation energy makes a scalar structural map for each frozen ResNet level.
    energy = feature.float().square().mean(1, keepdim=True).sqrt()
    kernels = energy.new_tensor([[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                                 [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                                 [[0, 1, 0], [1, -4, 1], [0, 1, 0]]])[:, None]
    maps = F.conv2d(F.pad(energy, (1, 1, 1, 1), mode="replicate"), kernels)
    return maps[:, :2], maps[:, 2:]


def pair_features(a, b, legacy_pair_features):
    f0 = legacy_pair_features(a, b)
    if f0.shape[1] != 35 or len(a) != 5 or len(b) != 5:
        raise ValueError("Expected the R02 35D features from five KonIQ ResNet levels")
    retained = [i for i, name in enumerate(F0_NAMES) if not name.endswith("global_cos")]
    columns = [f0[:, retained]]
    for left, right in zip(a[2:], b[2:], strict=True):
        native = F.cosine_similarity(left, right, dim=1)
        grid = F.cosine_similarity(F.adaptive_avg_pool2d(left, 4), F.adaptive_avg_pool2d(right, 4), dim=1)
        flat = native.flatten(1)
        qs = torch.quantile(flat, flat.new_tensor([.1, .25]), dim=1).T
        quad_q = torch.stack([torch.quantile(q.flatten(1), .1, dim=1) for q in split_quads(native)], dim=1)
        columns.extend((grid.flatten(1), qs, flat.amin(1, keepdim=True), quad_q))
        for t, r in zip(edge_maps(left), edge_maps(right), strict=True):
            areas_t, areas_r = [t, *split_quads(t)], [r, *split_quads(r)]
            columns.append(torch.stack([F.cosine_similarity(u.flatten(1), v.flatten(1), dim=1)
                                        for u, v in zip(areas_t, areas_r, strict=True)], dim=1))
    f1 = torch.cat(columns, dim=1)
    if f1.shape[1] != len(F1_NAMES) or not torch.isfinite(f0).all() or not torch.isfinite(f1).all():
        raise ValueError("Invalid F0/F1 pair features")
    return f0, f1


def geometric_view(image, tier, item_id, seed):
    if tier.startswith("crop"):
        from fr_target_crop import center_crop
        return center_crop(image, int(tier.removeprefix("crop")))
    rng = random.Random(f"a4/r03/content/{seed}/{item_id}/{tier}")
    w, h = image.size
    if tier == "shift10":
        dx, dy = ((w + 5) // 10) * rng.choice((-1, 1)), ((h + 5) // 10) * rng.choice((-1, 1))
        return image.transform(image.size, Image.Transform.AFFINE, (1, 0, -dx, 0, 1, -dy),
                               Image.Resampling.BICUBIC, fillcolor=(127, 127, 127))
    # Modify a half-width, half-height window; keeps the changed area at ~25%.
    bw, bh = max(1, w // 2), max(1, h // 2)
    left, top = rng.randrange(w - bw + 1), rng.randrange(h - bh + 1)
    box = (left, top, left + bw, top + bh)
    out = image.copy()
    if tier == "erase25":
        out.paste((127, 127, 127), box)
    elif tier == "swap25":
        # Exchange the top and bottom halves inside the selected window.
        edge = bh // 2
        if edge:
            out.paste(image.crop((left, top + bh - edge, left + bw, top + bh)), (left, top))
            out.paste(image.crop((left, top, left + bw, top + edge)), (left, top + bh - edge))
    else:
        raise ValueError(f"Unknown geometric tier {tier}")
    return out


def load_teacher(directory, calibration, device):
    from transformers import AutoImageProcessor, AutoModel

    required = ("config.json", "model.safetensors", "preprocessor_config.json")
    files = {n: sha_file(directory / n) for n in required}
    if (directory / "REVISION").is_file():
        files["REVISION"] = sha_file(directory / "REVISION")
    if any(v != calibration["dinov2_sha256"][k] for k, v in files.items()):
        raise ValueError("DINOv2 files differ from the frozen archived CLS teacher")
    processor = AutoImageProcessor.from_pretrained(directory, local_files_only=True, use_fast=False, trust_remote_code=False)
    model = AutoModel.from_pretrained(directory, local_files_only=True, trust_remote_code=False, use_safetensors=True)
    if model.config.model_type != "dinov2" or model.config.patch_size != 14 or model.config.hidden_size != 768:
        raise ValueError("Expected the pinned DINOv2-Base/14 model")
    return processor, model.requires_grad_(False).eval().to(device), files


def teacher_embeddings(dino, pixels):
    hidden = dino(pixel_values=pixels).last_hidden_state.float()
    patch = dino.config.patch_size
    h, w = pixels.shape[-2] // patch, pixels.shape[-1] // patch
    if hidden.shape[1] != 1 + h * w:
        raise ValueError("Expected exactly one CLS token and the full spatial patch lattice")
    raw = hidden[:, 1:].transpose(1, 2).reshape(len(pixels), hidden.shape[2], h, w)
    grid = F.normalize(F.adaptive_avg_pool2d(raw, 4), dim=1)
    return F.normalize(hidden[:, 0], dim=1), F.normalize(raw, dim=1), grid


def teacher_pair(left, right):
    cls = (left[0] * right[0]).sum(1).clamp(-1, 1)
    grid = (left[2] * right[2]).sum(1).clamp(-1, 1).mean((1, 2))
    native = (left[1] * right[1]).sum(1).clamp(-1, 1).flatten(1)
    p20 = torch.quantile(native, .20, dim=1)
    return dict(dino_cls=cls, dino_patch4x4_mean=grid, dino_patch_p20=p20, dino_mix=.5*cls + .35*grid + .15*p20)


def prepare_image(record, data, split, seed, processor):
    from fr_pairs import read_image, degrade

    target, matched, wrong = [read_image(data.assets[name][0])
                              for name in (record.target_path, record.matched_path, record.mismatched_path)]
    degraded = (read_image(data.cached_path(record)) if data.degraded_cache is not None else
                degrade(matched, record.id, record.degraded_variant))
    images = [target, matched, wrong, degraded, *(geometric_view(target, tier, record.id, seed) for tier in GEOMETRY[split])]
    raw = np.stack([np.asarray(im.resize((256, 256), Image.Resampling.BICUBIC), dtype=np.uint8) for im in images])
    digests = [hashlib.sha256(memoryview(np.ascontiguousarray(x))).hexdigest() for x in raw]
    teacher = processor(images=images, return_tensors="pt")["pixel_values"] if processor is not None else None
    return torch.from_numpy(raw).permute(0, 3, 1, 2), digests, teacher


@torch.inference_mode()
def extract_chunk(args, records, data, pool, koniq, teacher, author_by_id, calibration):
    from fr_content import encode_images, pair_features as legacy_features

    processor, dino, _ = teacher
    inputs = list(pool.map(lambda r: prepare_image(r, data, args.split, args.seed, processor), records))
    images = torch.stack([item[0] for item in inputs]).to(device=args.device, dtype=torch.float32).div_(255.)
    batch, nviews = images.shape[:2]
    pyramid = [x.unflatten(0, (batch, nviews)) for x in encode_images(koniq, images.flatten(0, 1))]
    embeddings = None
    if processor is not None:
        pixels = torch.stack([item[2] for item in inputs]).flatten(0, 1).to(args.device)
        embeddings = [x.unflatten(0, (batch, nviews)) for x in teacher_embeddings(dino, pixels)]
    geometry = GEOMETRY[args.split]
    tiers = (*ARCHIVED, *geometry)
    pairs = [(0, 1), (0, 2), (0, 3), *((i + 4, 1) for i in range(len(geometry)))]
    numbers, labels = {}, {k: [] for k in ("id", "group", "author_style", "tier", "target_sha256",
                                            "ref_sha256", "target_pixels_sha256", "ref_pixels_sha256",
                                            "archive_mask", "archived_c")}
    for it, ir in pairs:
        f0, f1 = pair_features([x[:, it] for x in pyramid], [x[:, ir] for x in pyramid], legacy_features)
        values = dict(features_f0=f0, features_f1=f1)
        if embeddings is not None:
            values.update(teacher_pair([x[:, it] for x in embeddings], [x[:, ir] for x in embeddings]))
        for name, value in values.items():
            numbers.setdefault(name, []).append(value.cpu())
    numeric = {name: torch.stack(v, dim=1).flatten(0, 1).numpy() for name, v in numbers.items()}
    if any(not np.isfinite(x).all() for x in numeric.values()):
        raise ValueError("Nonfinite feature or DINOv2 teacher")
    for record, item in zip(records, inputs, strict=True):
        refs = [None, record.matched_sha256, record.mismatched_sha256, record.degraded_png_sha256]
        for j, (tier, (it, ir)) in enumerate(zip(tiers, pairs, strict=True)):
            for name, value in dict(id=record.id, group=record.group, author_style=author_by_id[record.id], tier=tier,
                                    target_sha256=record.target_sha256, ref_sha256=refs[ir],
                                    target_pixels_sha256=item[1][it], ref_pixels_sha256=item[1][ir], archive_mask=j < 3,
                                    archived_c=record.content[j] if j < 3 else np.nan).items():
                labels[name].append(value)
    result = {**{name: np.asarray(x) for name, x in labels.items()}, **numeric}
    if dino is not None:
        mask = result["archive_mask"]
        low, high = calibration["tau_low"], calibration["tau_high"]
        old = np.clip((result["dino_cls"][mask] - low) / (high - low), 0, 1)
        delta = np.max(np.abs(result["archived_c"][mask] - old))
        if delta > .001:
            raise ValueError(f"Recomputed CLS fails archived calibrated labels (maximum absolute error {delta:.6g})")
    return result


def inputs_for(args):
    from fr_pairs import ARCHIVE_SHA256, FRPairs, archive_bytes, load_pairs

    raw = args.manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA:
        raise ValueError("Expected the pinned 1,529/429 A4 train/dev manifest")
    rows = json.loads(raw)["splits"]
    archive = args.repo / "fr-r02/archive"
    calibration = json.loads(archive_bytes(archive, "content_calibration.json"))
    records = sorted(load_pairs(rows, archive_dir=archive)[args.split], key=lambda r: r.id)
    if args.limit is not None:
        if not 0 < args.limit < len(records):
            raise ValueError("Preview --limit must be positive and smaller than the complete split")
        records = records[:args.limit]
    author = {r["id"]: r["author_style"] for r in rows[args.split]}
    data = FRPairs(records, args.asset_root, size=256, degraded_cache=args.degraded_cache)
    verified = data.verify(workers=args.workers)
    return records, author, data, calibration, {k: ARCHIVE_SHA256[k] for k in
            ("content_calibration.json", f"{args.split}_pairs.csv")}, verified


def read_part(path, stamp, ids, tiers):
    if not path.is_file() or not path.with_suffix(".sha256").is_file():
        return None
    if sha_file(path) != path.with_suffix(".sha256").read_text().strip():
        return None
    with np.load(path, allow_pickle=False) as obj:
        if (str(obj["part_protocol"].item()) != stamp or obj["id"].tolist() != [i for i in ids for _ in tiers]
                or obj["tier"].tolist() != list(tiers) * len(ids)):
            raise ValueError(f"Incompatible partial feature artifact {path}")
        return {k: obj[k].copy() for k in obj.files if k != "part_protocol"}


def extract(args):
    from preference_model.omni22.topiq import load_network

    records, author, pairs, calibration, archive, verified = inputs_for(args)
    print(f"Verified {len(records)} {args.split} IDs: {verified}", flush=True)
    koniq = load_network(weights=checked_weight(args.repo, "koniq")).requires_grad_(False).eval().to(args.device)
    teacher = load_teacher(args.dino_dir, calibration, args.device) if args.dino_dir else (None, None, {})
    versions = {p: importlib.metadata.version(p) for p in ["torch", "torchvision", "pyiqa", "timm", "Pillow", "numpy",
                                                           *(["transformers", "safetensors"] if args.dino_dir else [])]}
    files = [Path(__file__), Path(__file__).with_name("r03_model.py"), args.repo / "fr-r02/fr_pairs.py",
             args.repo / "fr-r02/fr_content.py", args.repo / "fr-r02/fr_target_crop.py",
             args.repo / "preference_model/omni22/topiq.py"]
    tiers = (*ARCHIVED, *GEOMETRY[args.split])
    info = dict(schema=1, split=args.split, complete_split=args.limit is None, sample_count=len(records),
                manifest_sha256=MANIFEST_SHA, backbone={"name": "official_koniq_resnet50", "sha256": WEIGHTS["koniq"][1]},
                archive_sha256=archive, code_sha256={p.name: sha_file(p) for p in files}, dino_sha256=teacher[2],
                dino_input="Original EXIF-transposed RGB view, official saved processor" if args.dino_dir else None,
                dino_teacher="raw cosine: CLS, mean 16 pooled patch-cell cosines, 20th percentile of all aligned native patch cosines; mix weights .5/.35/.15" if args.dino_dir else None,
                dino_archive_validation={"train_tau_low": calibration["tau_low"], "train_tau_high": calibration["tau_high"],
                                         "max_calibrated_abs_error": .001} if args.dino_dir else None,
                geometry="target only, at original EXIF RGB dimensions; matching source reference fixed",
                pixel_sha256="SHA256 of C-order 256x256 RGB uint8 pixels after bicubic square resize",
                seed=args.seed, batch_size=args.batch_size, tiers=list(tiers), versions=versions, precision="fp32",
                device_type=torch.device(args.device).type, device_name=torch.cuda.get_device_name(args.device)
                if torch.device(args.device).type == "cuda" else "cpu", cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), feature_dimensions={"features_f0": len(F0_NAMES), "features_f1": len(F1_NAMES)},
                row_order="sorted image id, then protocol tiers", source_verification=verified)
    stamp = hashlib.sha256(canonical(info).encode()).hexdigest()
    stem = args.split + (f"_preview{args.limit}" if args.limit is not None else "") + "_features"
    output, receipt = args.output / (stem + ".npz"), args.output / (stem + ".json")
    if output.is_file() and receipt.is_file():
        old = json.loads(receipt.read_bytes())
        if old.get("protocol_sha256") != stamp:
            raise FileExistsError(f"Existing feature artifact uses another protocol: {output}")
        if old.get("npz_sha256") == sha_file(output):
            print(f"Verified existing {output}", flush=True)
            return
    parts = args.output / ".parts" / stamp
    parts.mkdir(parents=True, exist_ok=True)
    start, new_samples, proc_seconds = time.perf_counter(), 0, 0.
    collected = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for pos in range(0, len(records), args.batch_size):
            group = records[pos:pos + args.batch_size]
            path = parts / f"{pos:05d}.npz"
            payload = read_part(path, stamp, [r.id for r in group], tiers)
            if payload is None:
                now = time.perf_counter()
                payload = extract_chunk(args, group, pairs, pool, koniq, teacher, author, calibration)
                proc_seconds += time.perf_counter() - now
                new_samples += len(group)
                atomic(path, lambda h: np.savez(h, part_protocol=np.asarray(stamp), **payload))
                digest = sha_file(path)
                atomic(path.with_suffix(".sha256"), lambda h: h.write((digest + "\n").encode()))
            for k, value in payload.items():
                collected.setdefault(k, []).append(value)
            done = pos + len(group)
            if pos == 0 or done == len(records) or (pos // args.batch_size) % 16 == 0:
                print(f"{args.split} {done}/{len(records)} IDs in {time.perf_counter() - start:.1f}s", flush=True)
    result = {k: np.concatenate(v) for k, v in collected.items()}
    if result["features_f1"].shape != (len(records) * len(tiers), len(F1_NAMES)):
        raise ValueError("Incomplete final F1 matrix")
    atomic(output, lambda h: np.savez_compressed(h, protocol_json=np.asarray(canonical(info)),
                                                feature_names_f0=np.asarray(F0_NAMES), feature_names_f1=np.asarray(F1_NAMES), **result))
    speed = new_samples / proc_seconds if proc_seconds else None
    summary = dict(protocol_sha256=stamp, npz_sha256=sha_file(output), rows=len(result["id"]), ids=len(records),
                   newly_processed_ids=new_samples, compute_decode_seconds=proc_seconds, elapsed_seconds=time.perf_counter()-start,
                   measured_ids_per_second=speed, projected_full_split_decode_compute_seconds=(1529 if args.split == "train" else 429)/speed if speed else None)
    if teacher[1] is not None:
        mask = result["archive_mask"]
        old = np.clip((result["dino_cls"][mask] - calibration["tau_low"]) / (calibration["tau_high"] - calibration["tau_low"]), 0, 1)
        summary["archived_calibrated_cls_max_absolute_error"] = float(np.max(np.abs(old-result["archived_c"][mask])))
    save_json(receipt, summary)
    print(json.dumps(summary, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "asset-root", "manifest", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--split", choices=("train", "dev"), required=True)
    parser.add_argument("--degraded-cache", type=Path, help="Verified archived degraded PNGs named by their SHA-256")
    parser.add_argument("--dino-dir", type=Path, help="Local archived DINOv2-Base config, processor and safetensors")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--limit", type=int, help="Write a separately named preview using the first N sorted IDs")
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 1:
        parser.error("Batch size and workers must be positive")
    args.repo = args.repo.resolve(strict=True)
    sys.path[:0] = [str(args.repo / "fr-r02"), str(args.repo)]
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.split + (f"_preview{args.limit}" if args.limit is not None else "")
    with (args.output / f".{stem}.lock").open("ab") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        extract(args)


if __name__ == "__main__":
    main()
