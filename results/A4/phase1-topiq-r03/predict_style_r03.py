"""Score SHA-pinned new RGB images with a selected R03 NR/FR pure-style checkpoint.

CSV input: id,image,image_sha256,reference,reference_sha256,target_style. NR
requires image and its digest; FR also requires the reference and its digest.
Omit id to use the image path. All paths are relative to --asset-root. The ten
prediction_<Style> columns are sigmoid preference scores in [0,1].
"""
import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import pickle
import re
from tempfile import NamedTemporaryFile


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--checkpoint-sha256", help="trusted full SHA if dev_report.json is not beside the weights")
    p.add_argument("--asset-root", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True, help="UTF-8 CSV manifest")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--overwrite", action="store_true", help="replace an existing output CSV")
    a = p.parse_args(argv)
    if a.batch_size < 1 or a.threads < 1:
        p.error("--batch-size and --threads must be positive")
    return a


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_sha(text):
    if not isinstance(text, str) or not re.fullmatch("[0-9a-fA-F]{64}", text):
        raise ValueError(f"Invalid full SHA-256: {text!r}")
    return text.lower()


def load_checkpoint(path, expected, repo, device):
    import torch
    import prepare_inputs
    import r03_model
    import train_style_r03 as core
    import train_style_ablation as phase13
    from pyiqa.archs import topiq_arch

    record_path = path.with_name("dev_report.json")
    record = json.loads(record_path.read_bytes()) if record_path.is_file() else None
    recorded = checked_sha(record["checkpoint_sha256"]) if record is not None else None
    explicit = checked_sha(expected) if expected is not None else None
    if recorded and explicit and recorded != explicit:
        raise ValueError("Expected checkpoint SHA differs from the adjacent dev receipt")
    anchor = recorded or explicit
    if anchor is None:
        raise ValueError("Supply an expected --checkpoint-sha256 or the matching dev_report.json")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != anchor:
            raise ValueError("Checkpoint SHA-256 mismatch")
        stream.seek(0)
        saved = torch.load(stream, map_location="cpu", weights_only=True)
    protocol, selection, state = saved["protocol"], saved["selection"], saved["model"]
    if (protocol["schema"] != 1 or tuple(protocol["styles"]) != prepare_inputs.MAIN
            or protocol["main10_sha256"] != core.MAIN10_SHA256 or not math.isfinite(selection["score"])
            or selection["weights"] not in {"raw", "ema"} or not isinstance(state, dict)):
        raise ValueError("Invalid R03 protocol, profile order, or checkpoint selection")
    if record is not None and (protocol != record["protocol"] or selection != record["selection"]):
        raise ValueError("Training receipt and checkpoint have different protocols or selections")
    mode, variant, gate = protocol["mode"], protocol["variant"], protocol["gate_init"]
    if (mode not in {"nr", "fr"} or variant not in {"post-attention", "mid-bridge", "mid-bridge-layer4"}
            or gate not in {"kadid", "transfer", "zero-last"}
            or (gate != "transfer" and (mode != "fr" or variant == "post-attention"))):
        raise ValueError("Unsupported R03 base model")
    keys = ("koniq", "kadid") if gate == "kadid" else ("koniq",)
    if protocol["official_sha256"] != {key:r03_model.WEIGHTS[key][1] for key in keys}:
        raise ValueError("Unexpected base initialization digests")
    head_source = repo / "results/A3/new10-pipeline/style_topiq.py"
    for source in (Path(topiq_arch.__file__), head_source):
        if digest(source) != protocol["source_sha256"][source.name]:
            raise ValueError(f"Installed inference architecture differs from training: {source.name}")
    spec = importlib.util.spec_from_file_location("_r03_pinned_preference", head_source)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    model_name = "cfanet_nr_koniq_res50" if mode == "nr" else "cfanet_fr_kadid_res50"
    # best.pt includes all pretrained and fitted parameters plus all BN buffers.
    # These two false flags keep both torchvision/timm and CFANet downloads off.
    model = topiq_arch.CFANet(model_name=model_name, use_ref=mode == "fr",
                              pretrained=False, backbone_pretrain=False)
    model.score_linear = legacy.Preference(model, "mlp").head
    if "ablation" in protocol:
        ablation_source = Path(phase13.__file__)
        if digest(ablation_source) != protocol["source_sha256"][ablation_source.name]:
            raise ValueError("Phase 1.3 head and preprocessing code differs from the selected checkpoint")
        controls = protocol["ablation"]
        if (controls["head"] not in {"narrow", "wide", "query"} or type(controls["aux12"]) is not bool
                or controls["train_columns"] != (22 if controls["aux12"] else 10) or controls["dev_columns"] != 10
                or controls["size"] not in {256, 384} or controls["size"] != protocol["size"]
                or controls["resize_mode"] not in {"square", "short-side"}
                or controls["auxiliary_styles"] != (list(prepare_inputs.AUX) if controls["aux12"] else [])):
            raise ValueError("Unsupported 1.3 geometry, head or auxiliary style ordering")
        phase13.attach_head(model, {}, controls["head"], controls["train_columns"], protocol["seed"])
    else:
        if protocol["size"] != 256:
            raise ValueError("Phase 1.1/1.2 checkpoints require 256px square input")
        controls = dict(size=256, resize_mode="square")
    expected_state = model.state_dict()
    if expected_state.keys() != state.keys():
        raise ValueError("Checkpoint tensor names do not exactly cover the requested model")
    for name, baseline in expected_state.items():
        tensor = state[name]
        if not torch.is_tensor(tensor) or tensor.shape != baseline.shape or tensor.dtype != baseline.dtype:
            raise ValueError(f"Invalid tensor shape or dtype: {name}")
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError(f"Nonfinite checkpoint parameter or buffer: {name}")
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False).eval().to(device)
    return model, dict(protocol, ablation=controls), anchor


def field(row, *names, required=False):
    values = {row[name] for name in names if row.get(name)}
    if len(values) > 1 or (required and not values):
        raise ValueError(f"Missing or conflicting {names[0]} values")
    return next(iter(values), "")


def load_manifest(path, mode, styles):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        names = reader.fieldnames or []
        if not names or len(set(names)) != len(names) or "" in names:
            raise ValueError("Missing or duplicate CSV column names")
        rows, ids = [], set()
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Incorrect column count on line {reader.line_num}")
            image = field(row, "image", "target_path", required=True)
            image_sha = checked_sha(field(row, "image_sha256", "target_sha256", required=True))
            ref = field(row, "reference", "reference_path", "source_path", required=mode == "fr")
            ref_sha = field(row, "reference_sha256", "source_sha256", required=bool(ref))
            if bool(ref) != bool(ref_sha):
                raise ValueError(f"Reference path/digest must be provided together on line {reader.line_num}")
            rid = field(row, "id", "image_id") or image
            style = field(row, "target_style", "style")
            if rid in ids or (style and style not in styles):
                raise ValueError(f"Duplicate ID or unknown target style on line {reader.line_num}")
            ids.add(rid)
            rows.append(dict(id=rid, image=image, image_sha256=image_sha, reference=ref,
                             reference_sha256=checked_sha(ref_sha) if ref_sha else "", target_style=style))
    if not rows:
        raise ValueError("No input images")
    return rows


def verified_bytes(root, relative, expected):
    root = Path(root).resolve(strict=True)
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Expected a relative asset path: {relative}")
    full = (root / relative).resolve(strict=True)
    if not full.is_relative_to(root) or not full.is_file():
        raise ValueError(f"Image outside --asset-root or not a file: {relative}")
    raw = full.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Image SHA-256 mismatch: {relative}")
    return io.BytesIO(raw)


def batch_scores(rows, model, protocol, root, device):
    import torch
    import train_style_ablation as phase13
    # The exact bytes hashed are also those decoded. Group by full tensor shape
    # so short-side inference matches single-image geometry without extra padding.
    bins = {}
    for i, row in enumerate(rows):
        image = verified_bytes(root, row["image"], row["image_sha256"])
        reference = verified_bytes(root, row["reference"], row["reference_sha256"]) if row["reference"] else None
        inputs = phase13.inference_inputs(image, reference if protocol["mode"] == "fr" else None, protocol)
        bins.setdefault(tuple(inputs[0].shape), []).append((i, inputs))
    results = [None] * len(rows)
    with torch.inference_mode():
        for group in bins.values():
            batch = [torch.cat(x).to(device) for x in zip(*(inputs for _, inputs in group))]
            scores = model.forward_cross_attention(*batch).float().sigmoid().cpu()
            if scores.shape != (len(group), 10) or not torch.isfinite(scores).all():
                raise ValueError("Invalid ten-profile prediction")
            for (i, _), values in zip(group, scores.tolist(), strict=True):
                results[i] = values
    return results


def run(args):
    import torch
    from prepare_inputs import MAIN
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type not in {"cuda", "cpu"} or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"Unavailable inference device: {device}")
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    root = args.asset_root.resolve(strict=True)
    inputs = args.input.resolve(strict=True)
    output = args.output.resolve()
    if (output in (inputs, args.checkpoint.resolve(), args.checkpoint.with_name("dev_report.json").resolve())
            or (output.exists() and not args.overwrite)):
        raise FileExistsError("Choose a new output path or explicitly use --overwrite for an earlier CSV")
    model, protocol, checkpoint_sha = load_checkpoint(args.checkpoint, args.checkpoint_sha256,
                                                     args.repo.resolve(strict=True), device)
    rows = load_manifest(inputs, protocol["mode"], MAIN)
    if args.overwrite and any(output == (root / r[role]).resolve() for r in rows
                              for role in ("image", "reference") if r[role]):
        raise ValueError("Output CSV cannot replace an input image")
    target = any(r["target_style"] for r in rows)
    columns = ["id", "image", "image_sha256", "reference", "reference_sha256", "mode", "checkpoint_sha256",
               *["prediction_"+s for s in MAIN]]
    if target:
        columns += ["target_style", "target_style_score"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=output.parent, suffix=".part", delete=False, encoding="utf-8", newline="") as stream:
        staged = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            for first in range(0, len(rows), args.batch_size):
                chunk = rows[first:first+args.batch_size]
                values = batch_scores(chunk, model, protocol, root, device)
                for row, scores in zip(chunk, values, strict=True):
                    out = dict(row, mode=protocol["mode"], checkpoint_sha256=checkpoint_sha)
                    style = out.pop("target_style")
                    out.update(zip(("prediction_"+s for s in MAIN), scores, strict=True))
                    if target:
                        out.update(target_style=style, target_style_score=scores[MAIN.index(style)] if style else "")
                    writer.writerow(out)
            stream.close()
            if args.overwrite:
                staged.replace(output)
            else:
                os.link(staged, output)
        finally:
            staged.unlink(missing_ok=True)
    return dict(rows=len(rows), mode=protocol["mode"], variant=protocol["variant"], device=str(device),
                checkpoint_sha256=checkpoint_sha, output_sha256=digest(output))


if __name__ == "__main__":
    try:
        print(json.dumps(run(arguments()), sort_keys=True), flush=True)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError, EOFError,
            pickle.UnpicklingError, csv.Error) as exc:
        raise SystemExit(f"{Path(__file__).name}: {exc}") from None
