"""Apply two frozen TOPIQ predictors to two distinct human-rated technical panels."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
TRAIN = ROOT / "results/A3/new10-pipeline/tech-topiq"
sys.path.insert(0, str(ROOT))


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    spec = importlib.util.spec_from_file_location("frozen_tech_topiq", TRAIN / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.HERE = ROOT / "work/weekly-1210-nr/tech-features"
    mod.HERE.mkdir(parents=True, exist_ok=True)
    calibration = read(TRAIN / "predictions.csv")
    key = read(ROOT / "results/omni22/nr-rigor-v2/blind/key-b.csv")
    rows = [r for r in key if r["first_id"] == r["id"]]
    assert len(rows) == 132 and not {r["sha256"] for r in rows} & {r["sha256"] for r in calibration}
    assert mod.sha(mod.WEIGHTS) == mod.WEIGHTS_SHA
    torch.set_num_threads(2)
    model = mod.load_network(weights=mod.WEIGHTS).cpu().eval().requires_grad_(False)
    with np.load(TRAIN / "head.npz", allow_pickle=False) as h:
        weight, intercept = h["weight"], h["intercept"]
    def predict(batch, name):
        x, raw = mod.features(model,batch,name)
        return (1+4*raw).clip(1,5), (x @ weight + intercept).clip(1,5)
    anchors = [calibration[i] for i in (0,30,120,150)]
    anchor_predictions = predict(anchors, "published-four")
    errors = {field: float(np.max(np.abs(pred - [float(r[field]) for r in anchors])))
              for field,pred in zip(("official_1_5","technical_1_5"),anchor_predictions)}
    assert max(errors.values()) < 1e-4, errors
    official,tech = predict(rows, "human132")
    with (OUT/"topiq_scores.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["sha256","official_topiq_nr","tech_topiq_nr"])
        w.writerows((r["sha256"],o,t) for r,o,t in zip(rows,official,tech))
    receipt = dict(images=132, device="cpu", regression_max_abs=errors,
                   head_sha256=mod.sha(TRAIN/"head.npz"),official_sha256=mod.WEIGHTS_SHA,
                   scores_sha256=mod.sha(OUT/"topiq_scores.csv"))
    (OUT/"scores_receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
    archived_coco = read(ROOT/"results/omni22/human-review-20261120/2521f3b1baa3/quality.csv")
    legacy = [dict(id=r["task_id"],image=r["image"],sha256=r["image_sha256"]) for r in archived_coco]
    train_sources = {r["source"] for r in calibration if r["split"]=="train"}
    assert len(legacy)==73 and not {r["group"] for r in archived_coco} & train_sources
    assert not {r["sha256"] for r in legacy} & {r["sha256"] for r in calibration+rows}
    official_coco,tech_coco = predict(legacy,"legacy-coco73")
    with (OUT/"coco73_scores.csv").open("w",newline="",encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["id","image_sha256","official_topiq_nr","tech_topiq_nr"])
        w.writerows((r["id"],r["sha256"],o,t) for r,o,t in zip(legacy,official_coco,tech_coco))


if __name__ == "__main__":
    main()
