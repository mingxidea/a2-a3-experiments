#!/usr/bin/env python3
"""Score new images with a candidate Style-TOPIQ checkpoint produced by topiq_train.py."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import re
from tempfile import NamedTemporaryFile

import topiq_train as trainer


def read_inputs(path, asset_root, mode, styles):
    optional = {"id", "reference", "style"}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        if ("image" not in fields or len(fields) != len(set(fields))
                or not set(fields).issubset({"image", *optional})
                or (mode == "fr" and "reference" not in fields)):
            raise ValueError("Use image and optional id, reference, style columns; FR requires reference")
        rows = []
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Wrong number of input columns on line {reader.line_num}")
            if row.get("style") and row["style"] not in styles:
                raise ValueError(f"Unknown target style on line {reader.line_num}: {row['style']}")
            roles = ("image", "reference") if mode == "fr" else ("image",)
            paths = tuple(asset_path(asset_root, row[role], reader.line_num) for role in roles)
            rows.append((row, paths))
    if not rows:
        raise ValueError("At least one input image is required")
    return fields, rows


def asset_path(root, name, line):
    relative = Path(name)
    if not name.strip() or relative.is_absolute():
        raise ValueError(f"Expected a relative asset path on line {line}")
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Missing asset or path outside --asset-root on line {line}: {name}")
    return path


def load_checkpoint(path, expected, repo, styles):
    receipt_path = path.with_name("dev_report.json")
    has_receipt = receipt_path.is_file()
    receipt = json.loads(receipt_path.read_bytes()) if has_receipt else {}
    if not isinstance(receipt, dict):
        raise ValueError(f"Malformed checkpoint receipt: {receipt_path}")
    recorded = receipt.get("checkpoint_sha256")
    if has_receipt and (
        not isinstance(recorded, str) or not re.fullmatch(r"[0-9a-f]{64}", recorded)
    ):
        raise ValueError(f"Missing or invalid candidate checkpoint digest in {receipt_path}")
    if expected and recorded and expected != recorded:
        raise ValueError("--checkpoint-sha256 differs from the training receipt")
    expected = expected or recorded
    if not expected or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("Supply the training receipt beside the checkpoint or use --checkpoint-sha256")

    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("Candidate checkpoint SHA-256 mismatch")
        stream.seek(0)
        saved = trainer.torch.load(stream, map_location="cpu", weights_only=True)
    try:
        protocol = saved["protocol"]
        settings = protocol["settings"]
        mode, variant, seed, init = settings["mode"], settings["variant"], settings["seed"], protocol["init"]
        score = saved["selection"]["dev"]["macro"]["srcc"]
        model = saved["model"]
    except (KeyError, TypeError) as exc:
        raise ValueError("Missing training checkpoint metadata") from exc

    if (protocol.get("schema") != 1 or protocol.get("test_used") != 0
            or protocol.get("historical_selection_used") != 0 or protocol.get("styles") != list(styles)
            or mode not in ("nr", "fr") or variant not in trainer.VARIANTS or type(seed) is not int
            or init not in (("official", "transfer-nr") if mode == "fr" else ("official",))
            or not isinstance(score, (int, float)) or not math.isfinite(score)
            or not isinstance(model, dict)):
        raise ValueError("Unsupported candidate checkpoint protocol or selection metadata")
    if receipt and any(receipt.get(key) != value for key, value in (("mode", mode), ("variant", variant), ("init", init))):
        raise ValueError("Checkpoint and training receipt disagree")
    if protocol.get("pipeline_sha256") != trainer.digest(repo / trainer.PIPELINE / "style_topiq.py"):
        raise ValueError("Style-TOPIQ pipeline SHA-256 differs from candidate training")
    if protocol.get("trainer_sha256") != trainer.digest(Path(trainer.__file__)):
        raise ValueError("Candidate trainer SHA-256 differs from checkpoint provenance")
    st = trainer.st
    weights = st.FR_WEIGHTS if mode == "fr" and init == "official" else st.NR_WEIGHTS
    manifest = json.loads((repo / trainer.PIPELINE / "style_topiq_frozen.json").read_bytes())
    try:
        expected_weights = manifest["input_sha256"][weights.relative_to(repo).as_posix()]
    except (KeyError, TypeError) as exc:
        raise ValueError("Missing base weight digest in the archived v1 receipt") from exc
    if expected_weights is None or protocol.get("base_checkpoint_sha256") != expected_weights:
        raise ValueError("Candidate base weights differ from the archived v1 receipt")
    if trainer.digest(weights) != expected_weights:
        raise ValueError("Base weights SHA-256 mismatch")
    return mode, variant, init, seed, model


def score_batches(model, rows, device, batch_size, styles):
    torch, st = trainer.torch, trainer.st
    with torch.inference_mode():
        for offset in range(0, len(rows), batch_size):
            batch = rows[offset:offset + batch_size]
            inputs = zip(*(tuple(st.image_tensor(path, st.SIZE) for path in paths) for _, paths in batch), strict=True)
            tensors = tuple(torch.stack(group).to(device) for group in inputs)
            scores = model.forward_cross_attention(*tensors).sigmoid().cpu()
            if scores.shape != (len(batch), len(styles)) or not torch.isfinite(scores).all():
                raise RuntimeError("Invalid candidate score shape or values")
            for (row, _), values in zip(batch, scores.tolist(), strict=True):
                row = dict(row, **{f"prediction_{style}": value for style, value in zip(styles, values, strict=True)})
                if row.get("style"):
                    target = values[styles.index(row["style"])]
                    row["target_style_score"] = target
                    row["target_style_rank"] = 1 + sum(value > target for value in values)
                yield row


def write_output(output, fields, rows):
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=output.parent, prefix=".topiq-", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        os.link(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="The ten scores are independent. If style is provided, rank is among the ten scores for that image.",
    )
    parser.add_argument("--repo", required=True, type=Path, help="Official Style-TOPIQ repository checkout")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Candidate best.pt")
    parser.add_argument("--checkpoint-sha256", type=str.lower, help="Expected digest if dev_report.json is unavailable")
    parser.add_argument("--asset-root", required=True, type=Path, help="Root containing relative image and reference paths")
    parser.add_argument("--input", required=True, type=Path, help="CSV with image and optional reference, style, id")
    parser.add_argument("--output", required=True, type=Path, help="New CSV for ten scores and optional within-image style rank")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--batch-size", type=trainer.positive_int, default=4)
    parser.add_argument("--threads", type=trainer.positive_int, default=2)
    args = parser.parse_args()
    try:
        if args.output.exists() or args.output.is_symlink():
            raise ValueError("--output must be a new file")
        repo, root = args.repo.resolve(strict=True), args.asset_root.resolve(strict=True)
        trainer.load_dependencies(repo)
        torch, styles = trainer.torch, tuple(trainer.st.STYLES)
        device_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        device = torch.device(device_name)
        if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
            raise ValueError(f"Unavailable execution device: {device}")
        torch.set_num_threads(args.threads)
        mode, variant, init, seed, state = load_checkpoint(args.checkpoint, args.checkpoint_sha256, repo, styles)
        fields, rows = read_inputs(args.input, root, mode, styles)
        model, _ = trainer.prepare_candidate(mode, init, variant, seed)
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
        fields += [f"prediction_{style}" for style in styles]
        if "style" in fields:
            fields += ["target_style_score", "target_style_rank"]
        write_output(args.output, fields, score_batches(model, rows, device, args.batch_size, styles))
    except (OSError, ValueError, RuntimeError, ImportError, EOFError, pickle.UnpicklingError, csv.Error) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
