"""Score and verify the frozen 333-image OmniConsistency test panel."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import math
import sys
import types

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/weekly-1210-nr/omni"
WORK = ROOT / "work/weekly-1210-nr/omni"
BASE = ROOT / "results/style-modeling-data/dataset/omni"
A3 = ROOT / "results/A3/new10-pipeline"
STYLES = "Vector Pop_Art LEGO Line Poly Origami Oil_Painting 3D_Chibi Rick_Morty Ghibli".split()
MANIFEST = WORK / "manifest.csv"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_suffix(path.suffix + ".part")
    with draft.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    draft.replace(path)


def manifest():
    checks = json.loads((A3 / "style_topiq_test_receipt.json").read_bytes())
    test_file = A3 / "style_topiq_test_predictions.csv"
    freeze_file = A3 / "style_topiq_frozen.json"
    assert checks["predictions_sha256"] == sha(test_file)
    assert checks["freeze_sha256"] == sha(freeze_file)
    freeze = json.loads(freeze_file.read_bytes())
    for name, digest in freeze["input_sha256"].items():
        if "/omni/" in name:
            assert sha(ROOT / name) == digest, name
    index = read(BASE / "image-index.csv")
    group_folds, hash_folds = {}, {}
    for r in index:
        fold = r["training_split"]
        assert group_folds.setdefault(r["group"], fold) == fold
        for key in ("target_sha256", "reference_sha256"):
            assert hash_folds.setdefault(r[key], fold) == fold
    source = {r["id"]: r for r in index if r["training_split"] == "test"}
    labels = {r["id"]: r for r in read(BASE / "ratings.csv")}
    ordered = read(BASE / "anonymous-order.csv")
    assert len(ordered) == len(labels) == 2605
    for style in STYLES:
        ballot = [int(x) for x in (BASE / "ratings" / f"{style}.txt").read_text(encoding="utf-8-sig").split()]
        assert len(ballot) == len(ordered)
        assert all(value == int(labels[row["id"]][style]) for row,value in zip(ordered,ballot))
        rater = (BASE/"raters"/f"{style}.md").read_text(encoding="utf-8-sig").lower().replace(" ", "")
        assert ("gpt-6.2-sol" in rater or "gpt-6.2sol" in rater) and "high" in rater
    predictions = read(test_file)
    assert set(source) == {r["id"] for r in predictions} and len(predictions) == 333
    rows = []
    for r in predictions:
        a = source[r["id"]]
        y = labels[r["id"]]
        assert all(a[k] == r[k] for k in ("group", "author_style", "target_sha256", "reference_sha256"))
        for style in STYLES:
            assert 1 <= int(y[style]) <= 10
            assert abs((int(y[style]) - 1) / 9 - float(r["label_" + style])) < 4e-8
        assert sha(ROOT / a["target_path"]) == a["target_sha256"], a["target_path"]
        ref = ROOT / a["reference_path"]
        if ref.is_file():
            assert sha(ref) == a["reference_sha256"], ref
        rows.append(dict(id=a["id"], image=a["target_path"], image_sha256=a["target_sha256"],
                         reference=a["reference_path"], reference_sha256=a["reference_sha256"],
                         group=a["group"], author_style=a["author_style"], target_style=a["author_style"],
                         **{"label_"+s: y[s] for s in STYLES}))
    write(MANIFEST, rows)
    audit = dict(official_predictions_sha256=sha(test_file), split_counts=dict(Counter(r["training_split"] for r in index)),
                 test_rows=len(rows), source_groups=len({r["group"] for r in rows}),
                 source_digest_groups=len({r["reference_sha256"] for r in rows}), all_targets_sha_verified=len(rows),
                 local_reference_sha_verified=sum((ROOT / r["reference"]).is_file() for r in rows),
                 test_target_author_categories=len({r["author_style"] for r in rows}),
                 group_overlap=0, image_sha256_overlap=0, raw_integer_labels_normalization="(rating - 1) / 9")
    technical = read(ROOT / "results/style-modeling-data/ratings/technical-quality-simulated.csv")
    test_hashes = {r[k] for r in rows for k in ("image_sha256", "reference_sha256")}
    tech_overlap = {split: len({r["sha256"] for r in technical if r["split"] == split} & test_hashes)
                    for split in sorted({r["split"] for r in technical})}
    assert not any(tech_overlap.values())
    audit["tech_label_image_sha256_overlap"] = tech_overlap
    audit["archived_anonymous_ballot_cells_verified"] = len(STYLES) * len(ordered)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "split-audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf8")


def score(method, device):
    import torch
    import numpy as np
    sys.path.insert(0, str(ROOT))
    torch.set_num_threads(2)
    path = WORK / (method + ".csv")
    manifest = read(MANIFEST)
    rows = read(path) if path.is_file() else []
    for a, b in zip(manifest, rows):
        assert a["id"] == b["id"] and a["image_sha256"] == b["image_sha256"]
    todo = manifest[len(rows):]
    if not todo:
        return
    with torch.inference_mode():
        if method == "r03":
            source = ROOT / "work/a6-fr-r03/input/results/A4/phase1-topiq-r03"
            sys.path.insert(0, str(source))
            sys.modules.setdefault("fcntl", types.ModuleType("fcntl"))
            import predict_style_r03 as frozen
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            ckpt = source / "phase13/runs/nr-256-main10-narrow-s20261120/best.pt"
            model, protocol, checkpoint_sha = frozen.load_checkpoint(
                ckpt, "ed434f0fe1d28ed260f9eedb78c5a23e0184b2996571430fedb179a98d9e431b", ROOT, device)
            for start in range(0, len(todo), 8):
                batch = [dict(r, reference="") for r in todo[start:start+8]]
                scores = frozen.batch_scores(batch, model, protocol, ROOT, device)
                rows.extend(dict(id=r["id"], image_sha256=r["image_sha256"],
                                 **{"prediction_"+style: v for style,v in zip(STYLES, values)})
                            for r, values in zip(batch, scores))
                if (start//8+1) % 4 == 0:
                    write(path, rows)
                    print(method, len(rows), flush=True)
            (WORK/"r03-protocol.json").write_text(json.dumps(
                dict(checkpoint_sha256=checkpoint_sha,protocol=protocol), indent=2), encoding="utf8")
        elif method == "tech":
            from preference_model.omni22.topiq import image_tensor, load_network
            weights = ROOT / "work/topiq/weights/cfanet_nr_koniq_res50-9a73138b.pth"
            model = load_network(weights=weights).to(device).eval()
            head = np.load(A3 / "tech-topiq/head.npz", allow_pickle=False)
            features = []
            hook = model.score_linear.register_forward_pre_hook(lambda _, args: features.append(args[0].detach().cpu().numpy()))
            for start in range(0, len(todo), 8):
                batch = todo[start:start+8]
                imgs = torch.stack([image_tensor(ROOT / r["image"], 256) for r in batch]).to(device)
                official = model(imgs).reshape(-1).cpu().numpy()
                vals = np.clip(features.pop().astype("float64") @ head["weight"] + head["intercept"], 1, 5)
                rows.extend(dict(id=r["id"], image_sha256=r["image_sha256"], score=float(v), official=float(o))
                            for r, v, o in zip(batch, vals, official))
                if (start//8+1) % 4 == 0:
                    write(path, rows)
                    print(method, len(rows), flush=True)
            hook.remove()
        else:
            if method == "qrealign":
                from preference_model.omni22 import qrealign_finetune as q
                model = q.runtime_scorer(device, 5 if device == "cuda" else None)
                def infer(path, first):
                    return float(q.qualities(q.capture(model, [path], compare_native=first)["logits"]).item())
            else:
                from preference_model.omni22.latest_quality_clip import load_backend, pixels
                if method == "liqe":
                    torch.hub.set_dir(str(ROOT / "work/kodak-nr/liqe/torch/hub"))
                model, _, transform, _, _ = load_backend(method, device)
                def infer(path, first):
                    x = transform(pixels(path, device, method))
                    v = model(x).item()
                    return v if method == "liqe" else 1 + 4*v
            for r in todo:
                v = infer(ROOT / r["image"], not rows)
                assert math.isfinite(v)
                rows.append(dict(id=r["id"], image_sha256=r["image_sha256"], score=v))
                if len(rows) % 12 == 0:
                    write(path, rows)
                    print(method, len(rows), flush=True)
    write(path, rows)
    assert len(rows) == 333


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=("manifest", "r03", "tech", "qrealign", "liqe", "qualiclip"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    manifest() if a.method == "manifest" else score(a.method, a.device)





