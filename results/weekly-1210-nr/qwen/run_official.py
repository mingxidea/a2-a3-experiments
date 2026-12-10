"""Run one-image, ten-style blind scoring with local official Qwen3-VL weights."""
import argparse
import csv
from hashlib import sha256, file_digest
import json
import os
from pathlib import Path
import re
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "work/weekly-1210-nr"
OUT = ROOT / "results/weekly-1210-nr/qwen"
MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
STYLES = ("Vector", "Pop_Art", "LEGO", "Line", "Poly", "Origami", "Oil_Painting",
          "3D_Chibi", "Rick_Morty", "Ghibli")
DESCRIPTIONS = dict(zip(STYLES, ("flat vector illustration", "bold graphic pop art",
    "LEGO brick construction", "line-art drawing", "low-poly faceted illustration",
    "folded paper origami", "oil painting with visible paint strokes",
    "stylized 3D chibi character art", "Rick and Morty-style animated cartoon",
    "Studio Ghibli-style hand-drawn animation")))
SEED = "20261210"
CONTROL_COUNT = 24


def hash_path(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def prompt(styles):
    options = "\n".join(f"{i+1}. {DESCRIPTIONS[style]}" for i, style in enumerate(styles))
    return ("Judge ONLY the visible rendering style of this single image. Independently rate how strongly "
            "each of the ten styles is expressed. Multiple styles may match. Use a whole number 1–10 for "
            "each: 1=absent, 3=weak traces, 5=recognizable but mixed, 7=strong match, "
            "10=unmistakable exemplary match. Score style characteristics, not subject, attractiveness, "
            "sharpness or image quality. Give a JSON array of exactly ten integers in the listed order. "
            "Output only the array.\n" + options)


def parse(answer, styles):
    for match in re.finditer(r"\[[^\[\]]+\]", answer):
        try:
            values = json.loads(match.group())
        except ValueError:
            continue
        if len(values) == len(styles) and all(type(v) is int and 1 <= v <= 10 for v in values):
            return dict(zip(styles, values))
    return None


def manifest():
    data = rows(ROOT / "results/style-modeling-data/dataset/omni/image-index.csv")
    selected = [r for r in data if r["training_split"] == "test"]
    if len(selected) != 333 or len({r["target_sha256"] for r in selected}) != 333:
        raise ValueError("Expected 333 unique frozen test image hashes")
    return sorted(selected, key=lambda r: sha256((SEED+r["target_sha256"]).encode()).hexdigest())


def kodak_manifest():
    panel = ROOT / "results/A5/human-rate-audit"
    keys = rows(panel / "human_rate_audit_pairs_key.csv")
    if len(keys) != 60 or len({r["pair_id"] for r in keys}) != 60:
        raise ValueError("Expected 60 frozen Kodak pairs")
    hashes = {row[side+"_sha256"] for row in keys for side in ("A", "B")}
    assets = {row["sha256"]: row for row in json.loads((panel / "audit_asset_manifest.json").read_bytes())}
    return [dict(id=digest[:24], target_sha256=digest,
                 target_path=str(panel/"public"/assets[digest]["path"])) for digest in sorted(hashes)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=WORK / "models/Qwen3-VL-2B-Instruct")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--panel", choices=("omni","kodak"), default="omni")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.out is None:
        name = "official-qwen3-vl-2b.jsonl" if args.panel == "omni" else "official-kodak-blind60.jsonl"
        args.out = OUT / name

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(ROOT / "work/kodak-nr/qrealign/packages"))
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    transformers.utils.logging.disable_progress_bar()

    # A deterministic input order fixed by hash, independent of all labels.
    images = manifest() if args.panel == "omni" else kodak_manifest()
    controls = {r["target_sha256"] for r in images[:CONTROL_COUNT]} if args.panel == "omni" else set()
    images = images[:args.limit] if args.limit else images
    identity = dict(model=MODEL_ID, revision=REVISION, weights_sha256=hash_path(args.model / "model.safetensors"),
                    dtype="bfloat16" if args.device == "cuda" else "float32", device=args.device,
                    transformers=transformers.__version__, torch=torch.__version__)
    if args.out.exists():
        previous = [json.loads(line) for line in args.out.read_text(encoding="utf-8").splitlines()]
        if any(r["runtime"] != identity for r in previous):
            raise ValueError("Recorded scores come from a different runtime")
        completed = {(r["image_sha256"], r["variant"]) for r in previous}
    else:
        completed = set()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    if args.device == "cpu":
        torch.set_num_threads(4)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, dtype=dtype, device_map={"": args.device}, local_files_only=True,
        attn_implementation="sdpa").eval()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    begin = monotonic()
    with torch.inference_mode(), args.out.open("a", encoding="utf-8", newline="\n") as out:
        for index, row in enumerate(images, 1):
            digest = row["target_sha256"]
            variants = [("original_order", STYLES)]
            if digest in controls:
                variants.append(("reverse_order", STYLES[::-1]))
            if all((digest, name) in completed for name, _ in variants):
                continue
            path = (ROOT / row["target_path"]).resolve()
            if hash_path(path) != digest:
                raise ValueError(f"Test image hash mismatch: {row['id']}")
            with Image.open(path) as opened:
                image = opened.convert("RGB")
                image.thumbnail((512, 512), Image.Resampling.BICUBIC)
            for name, styles in variants:
                if (digest, name) in completed:
                    continue
                instruction = prompt(styles)
                # The tokenizer receives image pixels and the shared question only.
                messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                          {"type": "text", "text": instruction}]}]
                inp = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                    return_dict=True, return_tensors="pt").to(args.device)
                tokens = model.generate(**inp, do_sample=False, max_new_tokens=80)
                raw = processor.decode(tokens[0, inp["input_ids"].shape[-1]:], skip_special_tokens=True)
                ratings = parse(raw, styles)
                record = dict(id=row["id"], image_sha256=digest, variant=name, input_size=image.size,
                              prompt_sha256=sha256(instruction.encode()).hexdigest(), style_order=styles,
                              raw=raw, ratings=ratings, runtime=identity)
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                if not ratings:
                    print(f"Unparseable result at image {index}, {name}", flush=True)
            if index <= 4 or index % 10 == 0:
                print(f"{index}/{len(images)} images; {monotonic()-begin:.1f}s", flush=True)


if __name__ == "__main__":
    main()
