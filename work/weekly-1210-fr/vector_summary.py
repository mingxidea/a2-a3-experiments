"""Join decoded coefficient changes with observed static-decoder PSNR by adjacent interval."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


root = Path(__file__).resolve().parents[2]
work = root / "work/weekly-1210-fr"
out = root / "results/weekly-1210-fr"
groups = defaultdict(list)
for row in read(work / "run-records/vector_progression.csv"):
    groups[row["low"], row["high"]].append(row)
metrics = {(r["low"], r["high"]): r for r in read(out / "baseline_adjacent_pairs.csv")
           if r["metric"] == "psnr_db"}
assert set(metrics) == set(groups) and len(groups) == 11
rows = []
for interval, group in groups.items():
    assert len(group) == len({r["source"] for r in group}) == 24
    delta_active = [int(r["active_high"]) - int(r["active_low"]) for r in group]
    cosine = [float(r["cosine"]) for r in group if r["cosine"]]
    row = dict(low=interval[0], high=interval[1], sources=24,
               delta_nonzero_median=median(delta_active),
               delta_nonzero_min=min(delta_active), delta_nonzero_max=max(delta_active),
               median_l2_delta=median(float(r["l2_change"]) for r in group),
               median_cosine=median(cosine) if cosine else "",
               sources_losing_any_active=sum(int(r["active_low"]) > int(r["active_both"]) for r in group),
               sign_flips=sum(int(r["sign_changes"]) for r in group),
               mean_psnr_change=metrics[interval]["raw_delta"],
               psnr_win_fraction=metrics[interval]["favorable_fraction"])
    rows.append(row)
with (out / "content-vector-adjacent.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
