"""Compare frozen short-step scores with re-evaluated 30-step images."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import fmean

METRICS = ("nr_r03_target_style_score", "csd_top1", "lpips_cpu", "dino_mix")
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/weekly-1210-fr/step-count"
NATIVE = ROOT / "work/weekly-1210-fr/scores/native-factorial"


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_scores(folder, inventory_name):
    output = folder / "frozen_scores.csv"
    receipt = json.loads((folder / "official_nr_receipt.json").read_bytes())
    assert receipt["points_sha256"] == sha(output)
    assert receipt["inputs_sha256"] == sha(folder / inventory_name)
    return read(output)


def main():
    metrics = read(OUT / "metrics.csv")
    indexed = {(row["source"], row["tag"], row["steps"]): row for row in metrics}
    short = verified_scores(OUT, "frozen_inputs.csv")
    baseline = [row for row in verified_scores(NATIVE, "inputs.csv") if row["tag"].endswith("_historical")]
    assert len(baseline) == 16 and len(short) == 32
    points = []
    for score in [*short, *baseline]:
        tag, suffix = score["tag"].split("_")
        steps = {"s1": "1", "s8": "8", "historical": "30"}[suffix]
        evidence = indexed.pop((score["source"], tag, steps))
        for field in ("image_sha256", "reference_sha256"):
            assert score[field] == evidence[field], (score["id"], field)
        points.append(dict(source=score["source"], tag=tag, steps=steps,
                           image_sha256=score["image_sha256"], reference_sha256=score["reference_sha256"],
                           **{metric: float(score[metric]) for metric in METRICS}))
    assert not indexed
    by_key = {(r["source"], r["tag"], r["steps"]): r for r in points}
    summaries = []
    for steps in ("1", "8", "30"):
        conditions = [row for row in points if row["steps"] == steps]
        for metric in METRICS:
            contrasts = [row[metric] - by_key[row["source"], row["tag"], "30"][metric] for row in conditions]
            summaries.append(dict(steps=steps, metric=metric, n=len(conditions),
                                  mean=fmean(row[metric] for row in conditions),
                                  delta_vs_30=fmean(contrasts)))
    write(OUT / "frozen_comparison_per_image.csv", points)
    write(OUT / "frozen_comparison_summary.csv", summaries)


if __name__ == "__main__":
    main()

