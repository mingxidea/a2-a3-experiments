"""Fit one CPU-only technical-quality ridge head on frozen TOPIQ-NR features."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import pearsonr, spearmanr
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from preference_model.omni22.topiq import image_tensor, load_network

LABELS = ROOT / "results/style-modeling-data/ratings/technical-quality-simulated.csv"
WEIGHTS = ROOT / "work/topiq/weights/cfanet_nr_koniq_res50-9a73138b.pth"
WEIGHTS_SHA = "9a73138beb3748dd6a83365610ac88fa1cd53225342c77fc9ed44a3be461354c"
SIZE = 256
ALPHA = 10.0


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def split():
    with LABELS.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    train = [row for row in rows if row["split"] == "train"]
    holdout = [row for row in rows if row["split"] == "kodak_holdout"]
    assert len(train) == 120 and len(holdout) == 60 and len(rows) == 180
    assert len({r["id"] for r in rows}) == len({r["sha256"] for r in rows}) == len(rows)
    assert all(1 <= int(r["label"]) <= 5 for r in rows)
    groups = [Counter(r["source"] for r in part) for part in (train, holdout)]
    assert len(groups[0]) == 12 and len(groups[1]) == 6 and not set(groups[0]) & set(groups[1])
    assert all(source.startswith("coco-val2017-") for source in groups[0])
    assert all(source.startswith("kodim") for source in groups[1])
    return train, holdout


@torch.inference_mode()
def features(model, rows, name):
    vectors, predictions = [], []
    for row in rows:
        if sha(ROOT / row["image"]) != row["sha256"]:
            raise ValueError(f"Input image hash changed: {row['image']}")
    stamp = hashlib.sha256(json.dumps([name, WEIGHTS_SHA, SIZE, str(torch.__version__),
                     [[r["id"], r["sha256"]] for r in rows]], sort_keys=True).encode()).hexdigest()
    cache = HERE / f"features-{name}-{stamp[:12]}.npz"
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as data:
            return data["features"], data["official"]
    latest = []

    def pre_head(_module, args):
        latest.append(args[0].detach().cpu().numpy())

    hook = model.score_linear.register_forward_pre_hook(pre_head)
    try:
        for start in range(0, len(rows), 8):
            batch = torch.stack([image_tensor(ROOT / row["image"], SIZE) for row in rows[start:start+8]])
            output = model(batch).reshape(-1)
            vectors.append(latest.pop())
            predictions.append(output.numpy())
            print(f"{name} feature extraction {min(start+8, len(rows))}/{len(rows)}", flush=True)
    finally:
        hook.remove()
    x, official = np.concatenate(vectors).astype("float64"), np.concatenate(predictions).astype("float64")
    assert x.shape[0] == official.size == len(rows)
    assert np.isfinite(x).all() and np.isfinite(official).all()
    np.savez_compressed(cache, features=x, official=official)
    return x, official


def main():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert sha(WEIGHTS) == WEIGHTS_SHA
    train, holdout = split()
    protocol = dict(label_sha256=sha(LABELS), weight_sha256=WEIGHTS_SHA, device="cpu", threads=3,
                    torch=str(torch.__version__), preprocessing="EXIF transpose, RGB, bicubic 256x256",
                    features="frozen/eval CFANet score_linear input, official KonIQ ResNet50",
                    train=120, train_sources=12, holdout=60, holdout_sources=6,
                    alpha=ALPHA, alpha_selection="fixed before evaluation", official_score="1 + 4*raw",
                    score_range="report both models clipped to 1–5",
                    fitted_head="ridge with train-only feature centering, unscaled features, unpenalized intercept",
                    shared_images=0, shared_sources=0)
    (HERE / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    model = load_network(weights=WEIGHTS).cpu().eval().requires_grad_(False)
    x, official_train = features(model, train, "train")
    y = np.asarray([int(r["label"]) for r in train], dtype=np.float64)
    mean = x.mean(axis=0)
    centered = x - mean
    y_mean = float(y.mean())
    # Dual ridge avoids a larger feature-by-feature solve.
    dual = np.linalg.solve(centered @ centered.T + ALPHA * np.eye(len(train)), y - y_mean)
    weights = centered.T @ dual
    np.savez(HERE / "head.npz", weight=weights, intercept=y_mean-mean@weights)
    h, official_holdout = features(model, holdout, "kodak_holdout")
    prediction_rows, metrics = [], []
    for name, rows, vectors, official in (("train", train, x, official_train),
                                           ("kodak_holdout", holdout, h, official_holdout)):
        baseline = (1 + 4 * official).clip(1, 5)
        prediction = ((vectors-mean) @ weights + y_mean).clip(1, 5)
        true = np.array([int(row["label"]) for row in rows])
        for model_id, values in (("frozen TOPIQ-NR", baseline), ("Tech-TOPIQ-NR", prediction)):
            metrics.append(dict(split=name, model=model_id, n=len(rows), sources=len({r["source"] for r in rows}),
                                srcc=float(spearmanr(true, values).statistic),
                                plcc=float(pearsonr(true, values).statistic),
                                rmse=float(np.sqrt(np.square(true - values).mean()))))
        prediction_rows.extend(dict(id=r["id"], source=r["source"], style=r["style"], split=r["split"],
                                    image=r["image"], sha256=r["sha256"], label=r["label"],
                                    official_raw=float(raw), official_1_5=float(b), technical_1_5=float(p))
                               for r, raw, b, p in zip(rows, official, baseline, prediction))
    for filename, rows in (("predictions.csv", prediction_rows), ("summary.csv", metrics)):
        with (HERE / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
