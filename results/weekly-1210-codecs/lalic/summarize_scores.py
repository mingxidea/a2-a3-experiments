import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

out = Path(__file__).resolve().parent
table = out / "unified-scores.csv"
receipt = json.loads((out / "unified-receipt.json").read_bytes())
assert receipt["manifest_sha256"] == digest(out / "all-settings.csv")
assert receipt["output_sha256"] == digest(table)
expected = {"fr", "dino", "ms_ssim", "lpips"}
assert expected == receipt["metrics"].keys()
for metric in expected - {"dino"}:
    assert receipt["metrics"][metric]["rows"] == receipt["metrics"][metric]["current_keys"] == 144
dino_receipt = receipt["metrics"]["dino"]
metrics = ("bpp", "psnr_db", "ssim", "ms_ssim", "lpips", "dino_mix")
with table.open(encoding="utf-8-sig", newline="") as stream:
    rows = list(csv.DictReader(stream))

if dino_receipt["rows"] != 144:
    work = out.parents[2] / "work/weekly-1210-codecs/scores"
    extension = json.loads((work / "lalic-q2/dino.receipt.json").read_bytes())
    assert dino_receipt["rows"] == dino_receipt["current_keys"] == 120
    assert extension["rows"] == extension["current_keys"] == 24
    for h in ("torch", "cpu", "scorer_sha256", "weights"):
        assert dino_receipt[h] == extension[h]
    extension_records = json.loads((work / "lalic-q2/dino.json").read_bytes())
    cache = json.loads((work / "lalic/dino.json").read_bytes())
    assert len(cache) == 144
    for row in rows:
        key = row["image_sha256"] + "/" + row["reference_sha256"]
        for field, value in cache[key].items():
            assert float(row[field]) == value
        if row["setting"] == "q2-native":
            assert cache[key] == extension_records[key]

groups = defaultdict(list)
for row in rows:
    assert all(math.isfinite(float(row[m])) for m in metrics)
    groups[row["setting"]].append(row)
assert len(groups) == 6 and len(rows) == 144
expected_sources = {f"kodim{n:02d}" for n in range(1, 25)}
summary = []
for setting, group in sorted(groups.items()):
    assert {r["source"] for r in group} == expected_sources and len(group) == 24
    means = {m: statistics.mean(float(r[m]) for r in group) for m in metrics}
    summary.append({"setting": setting, "n": len(group), **means})
with (out / "unified-summary.csv").open("w", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
for row in summary:
    print(row)

