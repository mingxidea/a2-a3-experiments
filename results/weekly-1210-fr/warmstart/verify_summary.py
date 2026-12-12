"""Recheck paired PSNR counts and source bootstrap from the published CSV files."""
import csv
from itertools import product
import json
from math import ceil, isclose
from pathlib import Path
from statistics import fmean


def verify(directory):
    expected = json.loads((directory / "outcome.json").read_bytes())
    with (directory / "paired_by_source_style.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 24 and len({(row["source"], row["style"]) for row in rows}) == 24
    for row in rows:
        assert row["Q8_R015_bytes"] == row["R010warm_R015_bytes"]
        anchor = float(row["psnr_db_anchor"])
        for arm in ("Q8", "R010warm"):
            assert isclose(float(row[f"psnr_db_{arm}"]) - anchor,
                           float(row[f"psnr_db_{arm}_step"]), abs_tol=1e-12)
    old = [float(row["psnr_db_Q8_step"]) > 0 for row in rows]
    new = [float(row["psnr_db_R010warm_step"]) > 0 for row in rows]
    assert sum(b and not a for a, b in zip(old, new)) == expected["repaired"]
    assert sum(a and not b for a, b in zip(old, new)) == expected["new_regressions"]
    means = [fmean(float(row["psnr_db_warm_minus_Q8"]) for row in rows if row["source"] == source)
             for source in expected["matched_sources"]]
    bootstrap = sorted(fmean(draw) for draw in product(means, repeat=len(means)))
    interval = [bootstrap[ceil(q * len(bootstrap)) - 1] for q in (0.025, 0.975)]
    assert all(isclose(a, b, abs_tol=1e-12) for a, b in zip(interval, expected["psnr_ci95"]))
    assert isclose(fmean(means), expected["mean_effect"]["psnr_db"], abs_tol=1e-12)
    print(f"{directory.name}: {sum(old)}/24 -> {sum(new)}/24; {fmean(means):+.5f} dB; CI {interval}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    verify(root)
    verify(root / "support-fill")
