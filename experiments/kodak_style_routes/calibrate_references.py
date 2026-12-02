"""Calibrate the frozen appearance metric on COCO fitting references."""

import json
from statistics import mean

import numpy as np

from .evaluate import BASE, metrics, sha, write_csv

COCO = BASE.parents[1] / "work/omni22/phase2-packets/coco-bank/images"


def main():
    input_dir = BASE / "input"
    report = BASE / "report"
    report.mkdir(parents=True, exist_ok=True)
    data = json.loads((input_dir / "manifest.json").read_bytes())
    card, _, centers, _ = metrics.frozen_reference(
        metrics.WORK / "phase2-v2", metrics.PHASE2 / "model-v2")
    identity = metrics.features.encoder_identity()
    if identity != card["encoder_identity"]:
        raise ValueError("Frozen CSD encoder identity mismatch")
    names = card["raters"]
    entries, images = [], {}
    for style in data["styles"]:
        for ref in style["refs"]:
            for role, path, fingerprint in (
                ("fitting_reference", input_dir / ref["path"], ref["sha256"]),
                ("raw_coco", COCO / (ref["source_id"].rsplit("-", 1)[1] + ".jpg"),
                 ref["source_sha256"]),
            ):
                if sha(path) != fingerprint:
                    raise ValueError(f"Image fingerprint differs: {path}")
                images[fingerprint] = path
                entries.append(dict(style=style["id"], source=ref["source_id"], role=role,
                                    sha256=fingerprint))
    device = metrics.features.device_name()
    encoded = metrics.embedding_cache(images, report / "reference_csd_cache.npz", identity,
                                      "csd references", 768, device,
                                      lambda: metrics.features.encoders.load_encoder("csd", device), 0)
    scores = {key: np.clip(encoded[key] @ centers.T, -1, 1) for key in images}
    for row in entries:
        similarity = scores[row["sha256"]]
        target = names.index(row["style"])
        predicted = int(np.argmax(similarity))
        row.update(target_cosine=float(similarity[target]), target_top1=int(target == predicted),
                   predicted_style=names[predicted])
    summary = []
    for style in ("all", *names):
        for role in ("fitting_reference", "raw_coco"):
            subset = [row for row in entries if (style == "all" or row["style"] == style)
                      and row["role"] == role]
            summary.append(dict(style=style, role=role, count=len(subset),
                                mean_target_cosine=mean(r["target_cosine"] for r in subset),
                                target_top1_count=sum(r["target_top1"] for r in subset),
                                target_top1_rate=mean(r["target_top1"] for r in subset)))
    write_csv(report / "reference_calibration.csv", entries)
    write_csv(report / "reference_calibration_by_style.csv", summary)
    (report / "reference_calibration.md").write_text(
        "# COCO 风格参考的 CSD 校准\n\n"
        "66 张 COCO 风格参考参与路线拟合，使用三张不同于 Kodak 的 COCO 源图。"
        "这里用与 Kodak 相同的冻结 CSD 编码器和官方训练集风格中心衡量这些参考图的可识别度，"
        "它们属于拟合输入，不能作为 Kodak 性能上界。\n\n"
        "原始 COCO 按源图展开 22 个目标风格，每张重复 22 次。"
        "整体 Top-1 因枚举所有目标固定为 1/22，CSD 余弦可作同内容外观变化的基线。\n",
        encoding="utf-8")
    print(summary[:2], flush=True)


if __name__ == "__main__":
    main()
