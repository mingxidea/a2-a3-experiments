"""Paired position contrast in the two fixed orderings on the 24 control images."""
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    manifest = HERE.parent/"omni/per-image-predictions.csv"
    with manifest.open(encoding="utf-8-sig",newline="") as stream:
        groups = {r["image_sha256"]:r["group"] for r in csv.DictReader(stream)}
    by_image = defaultdict(dict)
    for line in (HERE/"official-qwen3-vl-2b.jsonl").read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        by_image[r["image_sha256"]][r["variant"]] = r
    contrasts = []
    for sha,variants in by_image.items():
        if "reverse_order" not in variants:
            continue
        first,reverse = (variants[v] for v in ("original_order","reverse_order"))
        order = first["style_order"]
        assert order[::-1]==reverse["style_order"] and len(order)==10
        a = np.array([first["ratings"][style] for style in order])
        b = np.array([reverse["ratings"][style] for style in order])
        delta = np.r_[a[:5]-b[:5], b[5:]-a[5:]]
        contrasts.append(dict(image_sha256=sha,source=groups[sha],early_minus_late=delta.mean(),
                              aligned_style_mae=np.abs(a-b).mean(),
                              aligned_slot_mae=np.abs(a-b[::-1]).mean()))
    assert len(contrasts)==24
    with (HERE/"order-position-by-image.csv").open("w",encoding="utf8",newline="") as stream:
        w = csv.DictWriter(stream,fieldnames=list(contrasts[0]))
        w.writeheader()
        w.writerows(contrasts)
    labels,ix = np.unique([r["source"] for r in contrasts],return_inverse=True)
    rng = np.random.default_rng(121005)
    draws = rng.multinomial(len(labels),np.ones(len(labels))/len(labels),size=5000)
    weights = draws[:,ix]
    values = np.array([r["early_minus_late"] for r in contrasts])
    reps = weights @ values / weights.sum(axis=1)
    result = dict(images=len(contrasts),source_groups=len(labels),bootstrap_reps=len(reps),
                  early_minus_late=values.mean(),ci95=np.quantile(reps,[.025,.975]).tolist(),
                  images_with_positive_early_minus_late=int((values>0).sum()),
                  mean_absolute_change_same_style=np.mean([r["aligned_style_mae"] for r in contrasts]),
                  mean_absolute_change_same_list_position=np.mean([r["aligned_slot_mae"] for r in contrasts]))
    (HERE/"order-position-receipt.json").write_text(json.dumps(result,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
