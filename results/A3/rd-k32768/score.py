"""Frozen full- and no-reference metrics with independent worker processes."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NR_ROOT = ROOT / "work/kodak-nr"
VENDOR = NR_ROOT / "liqe/vendor"
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("USE_TF", "0")
COLUMNS = {
    "fr": ("psnr_db", "ssim"),
    "lpips": ("lpips",),
    "clip_i": ("clip_i",),
    "ms_ssim": ("ms_ssim",),
    "dists": ("dists",),
    "topiq_fr": ("topiq_fr",),
    "dinov2": ("dinov2",),
    "liqe": ("liqe",),
    "qualiclip": ("qualiclip",),
    "qrealign": ("qrealign",),
    "topiq_nr": ("topiq_nr",),
    "csd": ("csd", "target_rank"),
}
NR = {"liqe", "qualiclip", "qrealign", "topiq_nr"}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stamp(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def weights(metric, torch_hub):
    model_root = ROOT / "work/models"
    qrealign = NR_ROOT / "qrealign/model"
    files = {
        "lpips": [torch_hub / "checkpoints/alexnet-owt-7be5be79.pth"],
        "dists": [torch_hub / "checkpoints" / name for name in
                  ("vgg16-397923af.pth", "DISTS_weights-f5e65c96.pth")],
        "clip_i": [model_root / "preferences/clip-vit-base-patch32/pytorch_model.bin"],
        "dinov2": [model_root / "sc/dinov2-base" / name for name in
                   ("model.safetensors", "config.json", "preprocessor_config.json")],
        "topiq_fr": [ROOT / "work/topiq/weights/cfanet_fr_kadid_res50-2c4cc61d.pth"],
        "topiq_nr": [ROOT / "work/topiq/weights/cfanet_nr_koniq_res50-9a73138b.pth"],
        "liqe": [NR_ROOT / "liqe/weights/liqe_koniq.pt",
                 NR_ROOT / "liqe/torch/hub/clip/ViT-B-32.pt"],
        "qualiclip": [NR_ROOT / "qualiclip/checkpoints" / name for name in
                      ("qualiclip.pth", "RN50.pt")],
        "qrealign": [qrealign / "model.safetensors", *sorted(qrealign.glob("*.json"))],
        "csd": [model_root / "preferences/csd-vit-l/pytorch_model.bin",
                ROOT / "results/codec-demo/centers.npz"],
    }.get(metric, [])
    if metric == "lpips":
        from importlib.util import find_spec
        spec = find_spec("lpips")
        if spec is None:
            raise ModuleNotFoundError("lpips")
        files.append(Path(spec.origin).parent / "weights/v0.1/alex.pth")
    result = {}
    for path in files:
        digest = sha(path)
        prefix = path.stem.rsplit("-", 1)[-1]
        if prefix in {"7be5be79", "397923af", "f5e65c96", "2c4cc61d", "9a73138b"}:
            if not digest.startswith(prefix):
                raise ValueError(f"Checkpoint hash mismatch: {path}")
        result[str(path.resolve())] = digest
    return result


def build(metric, torch_hub):
    from PIL import Image
    from experiments.codec_demo.evaluate import pixels, scorer

    if metric == "fr":
        return lambda p, r, s: pixels(dict(image=p, reference=r, group="A3"))
    if metric in {"liqe", "qualiclip", "qrealign"}:
        calc = scorer(metric)
        return lambda p, r, s: {metric: float(calc(p)[metric])}

    import torch
    from experiments.codec_demo.fr_supplement import tensor

    torch.set_num_threads(2)
    torch.hub.set_dir(str(torch_hub))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if metric == "lpips":
        import lpips
        model = lpips.LPIPS(net="alex", version="0.1").eval().to(device)
        @torch.inference_mode()
        def perceptual(p, r, s):
            return {metric: model(tensor(p, device), tensor(r, device), normalize=True).item()}
        return perceptual
    if metric == "csd":
        from experiments.codec_demo.edition_style_eval import similarity_scorer, target_result
        calc = similarity_scorer()
        def style_score(p, r, s):
            csd, rank, _ = target_result(calc([p])[0], s)
            return dict(csd=csd, target_rank=rank)
        return style_score
    if metric == "clip_i":
        from style_condition.encoders import load_encoder
        encoder = load_encoder("clip_b32", device)
        def content(p, r, s):
            with Image.open(p) as im, Image.open(r) as ref:
                a, b = encoder([im, ref])
            return {metric: float(a @ b)}
        return content
    if metric == "dinov2":
        from transformers import AutoImageProcessor, AutoModel
        checkpoint = ROOT / "work/models/sc/dinov2-base"
        processor = AutoImageProcessor.from_pretrained(checkpoint, local_files_only=True)
        model = AutoModel.from_pretrained(checkpoint, local_files_only=True).eval().to(device)
        @torch.inference_mode()
        def semantic(p, r, s):
            with Image.open(p) as im, Image.open(r) as ref:
                inputs = processor(images=[im.convert("RGB"), ref.convert("RGB")], return_tensors="pt")
                cls = model(**inputs.to(device)).last_hidden_state[:, 0]
            return {metric: torch.nn.functional.cosine_similarity(cls[:1], cls[1:]).item()}
        return semantic

    sys.path.insert(0, str(VENDOR))
    import pyiqa
    options = {}
    if metric in {"topiq_fr", "topiq_nr"}:
        checkpoint = ("cfanet_fr_kadid_res50-2c4cc61d.pth" if metric == "topiq_fr"
                      else "cfanet_nr_koniq_res50-9a73138b.pth")
        options = dict(pretrained_model_path=str(ROOT / "work/topiq/weights" / checkpoint),
                       backbone_pretrain=False)
    elif metric == "dists":
        options["pretrained_model_path"] = str(torch_hub / "checkpoints/DISTS_weights-f5e65c96.pth")
    model = pyiqa.create_metric(metric, device=device, **options)
    @torch.inference_mode()
    def paired(p, r, s):
        image = tensor(p, device)
        if metric == "topiq_nr":
            return {metric: model(image).item()}
        ref = tensor(r, device)
        if ref.shape != image.shape:
            raise ValueError(f"FR sizes differ for {p} and {r}")
        return {metric: model(image, ref).item()}
    return paired


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    temp.replace(path)


def applicable(row, metric):
    return metric != "csd" or bool(row["style"])


def cache_key(row, metric, protocol):
    hashes = [protocol, row["image_sha256"]]
    if metric == "csd":
        hashes.append(row["style"])
    elif metric not in NR:
        hashes.append(row["reference_sha256"])
    return stamp(hashes)


def valid(values, metric):
    return values is not None and set(values) == set(COLUMNS[metric]) and all(
        math.isfinite(float(v)) or (k == "psnr_db" and v == "inf") for k, v in values.items()
    )


def worker(args, rows):
    metric = args.worker
    checkpoint_hashes = weights(metric, args.torch_hub)
    protocol = stamp([sha(Path(__file__)), metric, sorted(checkpoint_hashes.values())])
    cache = args.workspace / "scores" / f"{metric}.json"
    values = json.loads(cache.read_bytes()) if cache.is_file() else {}
    result = []
    hits = 0
    calc = None
    for row in rows:
        if not applicable(row, metric):
            result.append({})
            continue
        key = cache_key(row, metric, protocol)
        if valid(values.get(key), metric):
            hits += 1
        else:
            if calc is None:
                calc = build(metric, args.torch_hub)
            values[key] = calc(ROOT / row["image"], ROOT / row["reference"], row["style"])
            if not valid(values[key], metric):
                raise ValueError(f"Invalid {metric} result for {row['image']}: {values[key]}")
            write_json(cache, values)
        result.append(values[key])
    scored = sum(bool(r) for r in result)
    receipt = {"metric": metric, "pid": os.getpid(), "protocol": protocol,
               "inventory_sha256": sha(args.input),
               "weights_sha256": checkpoint_hashes, "applicable": sum(applicable(r, metric) for r in rows),
               "scored": scored, "cache_hits": hits, "inferences": scored - hits}
    receipt["missing"] = receipt["applicable"] - scored
    write_json(args.workspace / "scores" / f"{metric}.receipt.json", receipt)
    write_json(args.workspace / "scores" / f"{metric}.current.json", result)
    print(json.dumps(receipt, ensure_ascii=True), flush=True)


def inventory(path):
    if path.suffix.lower() == ".json":
        rows = json.loads(path.read_bytes())
    else:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Empty scoring inventory")
    digests = {}
    for row in rows:
        row.setdefault("style", "")
        for field in ("image", "reference"):
            path = (ROOT / row[field]).resolve()
            if path not in digests:
                digests[path] = sha(path)
            expected = row.get(f"{field}_sha256")
            if field == "image":
                expected = expected or row.get("sha256")
            if expected and expected != digests[path]:
                raise ValueError(f"Inventory hash mismatch: {path}")
            row[f"{field}_sha256"] = digests[path]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE / "scored.csv")
    parser.add_argument("--workspace", type=Path, default=HERE)
    fallback = Path("M:/风格建模备份-20261119-1639/work/a2-codec-deps/torch/hub")
    local_hub = ROOT / "work/a2-codec-deps/torch/hub"
    default_hub = local_hub if local_hub.is_dir() or os.name != "nt" else fallback
    parser.add_argument("--torch-hub", type=Path, default=Path(os.environ.get("A3_SCORE_TORCH_HUB", default_hub)))
    parser.add_argument("--metrics", nargs="+", choices=COLUMNS, default=list(COLUMNS))
    parser.add_argument("--worker", choices=COLUMNS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    rows = inventory(args.input)
    if args.worker:
        worker(args, rows)
        return

    failures = []
    for metric in dict.fromkeys(args.metrics):
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", metric,
                   "--input", str(args.input), "--workspace", str(args.workspace),
                   "--torch-hub", str(args.torch_hub)]
        status = subprocess.run(command).returncode
        if status:
            failures.append(metric)
            continue
        result = json.loads((args.workspace / "scores" / f"{metric}.current.json").read_bytes())
        for row, values in zip(rows, result, strict=True):
            row.update(values)
    fields = list(dict.fromkeys(field for row in rows for field in row))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_name(f"{args.output.name}.{os.getpid()}.tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(args.output)
    if failures:
        raise SystemExit(f"Scoring failed for: {', '.join(failures)}. Partial results at {args.output}")


if __name__ == "__main__":
    main()
