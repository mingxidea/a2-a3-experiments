#!/usr/bin/env python3
"""Fit the frozen FR content head on archived train tiers and export a dev alpha grid."""

import argparse
import csv
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader

from fr_content import (calibrate_style, encode_images, extract_batch, file_sha256, fit_head,
                        load_base, pair_features, save_head)
from fr_pairs import ARCHIVE_ROOT, ARCHIVE_SHA256, FRPairs, TIERS, load_pairs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "style-topiq-r01-training"))
from topiq_data import STYLES, load_rows
from topiq_evaluate import prediction_matrix, run_metadata


ALPHAS = {"a0125": 0.125, "a025": 0.25, "a05": 0.5, "a075": 0.75,
          "a1": 1.0, "a15": 1.5, "a2": 2.0, "a3": 3.0}
N_TIERS = len(TIERS)
R01_INFERENCE_BATCH = 4


def load_incumbent(checkpoint, records, rows):
    path = checkpoint.with_name("dev_predictions.csv")
    report = json.loads(checkpoint.with_name("dev_report.json").read_bytes())
    base_digest = file_sha256(checkpoint)
    if report["checkpoint_sha256"] != base_digest:
        raise ValueError("FR incumbent checkpoint SHA-256 differs from its R01 dev report")
    raw = path.read_bytes()
    predictions_digest = file_sha256(path)
    metadata = run_metadata(path, predictions_digest, baseline=False)
    if metadata["mode"] != "fr":
        raise ValueError("Expected an R01 FR incumbent")
    ids = [record.id for record in records]
    matched, recorded_meta = prediction_matrix(path, raw, ids, baseline=False)
    mismatched, _ = prediction_matrix(path, raw, ids, baseline=False,
                                      mismatch_rows={row["id"]: row for row in rows})
    if any(metadata[key] != value for key, value in recorded_meta.items()):
        raise ValueError("FR incumbent prediction CSV metadata differs from its report")
    r01_refs = {row["image_id"]: row["mismatch_reference_id"]
                for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))}
    if any(r01_refs[record.id] != record.mismatched_id for record in records):
        raise ValueError("R01 incumbent and frozen R02 archive use different dev mismatch maps")
    return np.stack((matched, mismatched), axis=1), base_digest, predictions_digest


@torch.inference_mode()
def extract_split(base, dataset, args, device, *, with_style):
    # The frozen incumbent was evaluated one reference tier at a time, in batches of four.
    batch_size = R01_INFERENCE_BATCH if with_style else args.batch_size
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=args.workers,
                        pin_memory=device.type == "cuda")
    features, targets, styles = [], [], []
    for count, batch in enumerate(loader, start=1):
        target = batch["target"].to(device, non_blocking=device.type == "cuda")
        references = batch["references"].to(device, non_blocking=device.type == "cuda")
        if with_style:
            pair_by_tier, style_by_tier = [], []
            for tier in range(N_TIERS):
                pair, style = extract_batch(base, target, references[:, tier].contiguous(), include_style=True)
                pair_by_tier.append(pair)
                style_by_tier.append(style)
            pair = torch.stack(pair_by_tier, dim=1).flatten(0, 1)
            styles.append(torch.stack(style_by_tier, dim=1).cpu())
        else:
            references = references.flatten(0, 1)
            pyramid = encode_images(base, torch.cat((target, references), dim=0))
            target_pyramid = [level[:len(target)].repeat_interleave(N_TIERS, dim=0) for level in pyramid]
            reference_pyramid = [level[len(target):] for level in pyramid]
            pair = pair_features(target_pyramid, reference_pyramid)
        features.append(pair.cpu())
        targets.append(batch["content"].flatten())
        if count % 50 == 0:
            print(f"extracted {min(count * batch_size, len(dataset))}/{len(dataset)} targets", flush=True)
    return torch.cat(features), torch.cat(targets), torch.cat(styles) if with_style else None


def write_predictions(path, records, scores, content):
    columns = ["image_id", "tier", "reference_sha256", *(f"prediction_{style}" for style in STYLES),
               "content_prediction"]
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for index, record in enumerate(records):
            digests = (record.matched_sha256, record.mismatched_sha256, record.degraded_png_sha256)
            for tier_index, (tier, digest) in enumerate(zip(TIERS, digests, strict=True)):
                writer.writerow([record.id, tier, digest, *scores[index, tier_index].tolist(),
                                 content[index, tier_index].item()])


def fit(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False
    if args.output.exists():
        raise FileExistsError(args.output)
    splits, audit = load_rows(args.repo, args.ratings, expected_sha256=args.ratings_sha256)
    records = load_pairs(splits, args.archive)
    recorded_style, base_digest, predictions_digest = load_incumbent(args.base, records["dev"], splits["dev"])
    data = {split: FRPairs(split_records, args.assets, size=256) for split, split_records in records.items()}
    verified = {}
    for split, dataset in data.items():
        print(f"verifying archived {split} pairs", flush=True)
        verified[split] = dataset.verify(workers=args.verify_workers)
    base = load_base(args.repo, args.base, device, expected_sha256=base_digest)
    print("extracting dev with original FR scoring", flush=True)
    dev_features, _, raw_style = extract_split(base, data["dev"], args, device, with_style=True)
    raw_comparison = raw_style[:, :2].numpy()
    if not np.allclose(raw_comparison, recorded_style, rtol=0, atol=args.incumbent_atol):
        difference = np.abs(raw_comparison - recorded_style)
        raise ValueError(f"R01 incumbent reproduction failed. Maximum absolute differences by tier: "
                         f"{difference.max(axis=(0, 2)).tolist()}")
    max_difference = dict(zip(TIERS[:2], np.abs(raw_comparison - recorded_style).max(axis=(0, 2)).tolist(),
                              strict=True))
    print(f"verified original FR reproduction: {max_difference}", flush=True)
    print("extracting training content features", flush=True)
    features, targets, _ = extract_split(base, data["train"], args, device, with_style=False)
    del base
    matched_indexes = torch.arange(0, len(targets), N_TIERS)
    head = fit_head(features, targets, ranking_pairs=torch.stack((matched_indexes, matched_indexes + 1), dim=1),
                    matched_indexes=matched_indexes, epochs=args.epochs, batch_size=args.fit_batch_size,
                    hidden_dim=args.hidden_dim, learning_rate=args.learning_rate, seed=args.seed, device=device)
    with torch.no_grad():
        content = head(dev_features.to(device)).cpu().reshape(-1, N_TIERS)
    if not torch.isfinite(content).all():
        raise ValueError("Nonfinite predicted content")
    head.cpu()
    protocol = {
        "schema": 1,
        "base_checkpoint_sha256": base_digest,
        "r01_predictions_sha256": predictions_digest,
        "train_dev_input_sha256": audit["input_sha256"],
        "archive_sha256": ARCHIVE_SHA256,
        "code_sha256": {name: file_sha256(Path(__file__).with_name(name))
                         for name in ("fr_fit.py", "fr_content.py", "fr_pairs.py")},
        "verified_assets": verified,
        "incumbent_inference_batch_size": R01_INFERENCE_BATCH,
        "incumbent_abs_tolerance": args.incumbent_atol,
        "incumbent_max_absolute_difference": max_difference,
        "anchor": head.anchor.item(),
        "anchor_definition": "mean fitted content prediction on matched train pairs",
        "fit_only_split": "train",
        "candidate_grid": ALPHAS,
        "settings": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "prediction_scale": [0, 1],
        "tiers": TIERS,
        "styles": STYLES,
        "torch": str(torch.__version__),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fr-fit-", dir=args.output.parent) as scratch:
        stage = Path(scratch) / args.output.name
        stage.mkdir()
        write_predictions(stage / "original.csv", records["dev"], raw_style, content)
        for stem, alpha in ALPHAS.items():
            adjusted = calibrate_style(raw_style.reshape(-1, len(STYLES)), content.flatten(), alpha,
                                       anchor=head.anchor).reshape_as(raw_style)
            write_predictions(stage / f"{stem}.csv", records["dev"], adjusted, content)
            save_head(stage / f"{stem}.pt", head, args.base, alpha,
                      metadata={"archive_sha256": ARCHIVE_SHA256, "ranking_weight": 0.10})
        protocol["outputs_sha256"] = {path.name: file_sha256(path) for path in sorted(stage.iterdir())}
        (stage / "protocol.json").write_text(json.dumps(protocol, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        stage.rename(args.output)
    print(f"wrote dev candidates to {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "ratings", "assets", "base", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=ARCHIVE_ROOT)
    parser.add_argument("--ratings-sha256")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--verify-workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--fit-batch-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=48)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--incumbent-atol", type=float, default=2e-5)
    args = parser.parse_args()
    if (min(args.batch_size, args.verify_workers, args.threads) < 1 or args.workers < 0
            or not np.isfinite(args.incumbent_atol) or args.incumbent_atol < 0):
        parser.error("Invalid extraction batch size, worker count, thread count, or incumbent tolerance")
    fit(args)


if __name__ == "__main__":
    main()
