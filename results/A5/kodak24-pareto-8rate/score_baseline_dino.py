"""Recompute DINOv2 content scores against the Kodak originals using the pinned A4 feature functions."""
import argparse
import ast
import csv
import hashlib
import io
import json
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
import torch
from PIL import Image
from torch.nn import functional as F
from transformers import AutoImageProcessor, AutoModel

def digest(data):
    return hashlib.sha256(data).hexdigest()

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def features(archive):
    src = (archive / "phase1-topiq-r03/fr_r03_features.py").read_bytes().replace(b"\r\n", b"\n")
    assert digest(src) == "e311c732d41e3871ce94ffa96ee0f3bebeea2c1d3555b9bfebdd82a7d30d4f01"
    # Import just the two pure functions. The rest of the training module imports POSIX fcntl.
    body = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in ("teacher_embeddings", "teacher_pair")]
    scope = {"torch": torch, "F": F}
    exec(compile(ast.Module(body=body, type_ignores=[]), "pinned_A4_features", "exec"), scope)
    return scope["teacher_embeddings"], scope["teacher_pair"]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["asset-root", "archive", "model", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--input", type=Path, nargs="+", required=True)
    p.add_argument("--reference-root", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=8)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    archive_receipt = json.loads((args.archive / "phase0-audit/dino_spatial_receipt.json").read_bytes())
    model_hashes = archive_receipt["protocol"]["model_files_sha256"]
    for name, wanted in model_hashes.items():
        if sha(args.model / name) != wanted:
            raise ValueError(f"Unexpected model file {name}")
    embed, pair = features(args.archive)
    model = AutoModel.from_pretrained(str(args.model), local_files_only=True).eval().float().to(args.device)
    prep = AutoImageProcessor.from_pretrained(str(args.model), local_files_only=True, use_fast=False)
    groups = defaultdict(list)
    for path in args.input:
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                groups[row["reference_sha256"]].append(row)
    def checked(path, wanted, root=None):
        content = ((root or args.asset_root) / path).read_bytes()
        if digest(content) != wanted:
            raise ValueError(f"Image digest mismatch: {path}")
        return Image.open(io.BytesIO(content)).convert("RGB")
    def encode(images):
        return embed(model, prep(images=images,return_tensors="pt")["pixel_values"].to(args.device))
    output = []
    all_abs = []
    seen = set()
    cache = {}
    with torch.inference_mode():
        for ref_hash, rows in groups.items():
            ref = encode([checked(rows[0]["reference"], ref_hash, args.reference_root)])
            for start in range(0,len(rows),args.batch):
                batch = rows[start:start+args.batch]
                missing = {}
                for row in batch:
                    k = (row["sha256"], ref_hash)
                    if k not in cache:
                        missing[k] = checked(row["image"], row["sha256"])
                if missing:
                    scores = pair(encode(list(missing.values())), ref)
                    for i,k in enumerate(missing):
                        cache[k] = {m:float(v[i]) for m,v in scores.items()}
                for row in batch:
                    k = (row["source"],row["codec"],row["setting"])
                    if k in seen:
                        raise ValueError(f"Duplicate {k}")
                    seen.add(k)
                    out = {f:row[f] for f in ("source","codec","setting","sha256","reference_sha256","bpp")}
                    out.update(cache[(row["sha256"],ref_hash)])
                    if row.get("dinov2"):
                        out["dinov2"] = float(row["dinov2"])
                        out["cls_abs_error"] = abs(out["dinov2"]-out["dino_cls"])
                        all_abs.append(out["cls_abs_error"])
                    output.append(out)
            print(len(output), "scored", flush=True)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    temp = args.output.with_suffix(".tmp")
    with temp.open("w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(output[0])); w.writeheader(); w.writerows(output)
    temp.replace(args.output)
    receipt = {"rows":len(output),"references":len(groups),"unique_pairs":len(cache),"model_sha256":model_hashes,
               "inputs":{p.name:sha(p) for p in args.input},"output_sha256":sha(args.output),"device":args.device,
               "historical_cls_checks":len(all_abs),"max_absolute_error":max(all_abs,default=None)}
    args.output.with_suffix(".receipt.json").write_text(json.dumps(receipt, indent=2),encoding="utf-8")
    if all_abs and max(all_abs)>1e-4:
        raise ValueError(f"Historical CLS differs: {max(all_abs)}")

if __name__ == "__main__":
    main()


