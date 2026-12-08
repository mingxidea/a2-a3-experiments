"""Phase 0 gate: does the ~120 B content vector still beat the caption-only anchor at 0.005 bpp?

Reads the A6 per-image evaluation table for the three smoke sources, aggregates with the
project's two-level equal-weight rule, and prints the Phase 0 release criteria from the
A6 handoff.
"""
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

POINTS = Path(sys.argv[1] if len(sys.argv) > 1 else "/root/a6/work/evaluation/phase0_points.csv")
ROWS = Path("/root/a6/work/ultralow/rows.json")
METRICS = ("dino_mix", "dino_cls", "lpips_cpu", "official_topiq_nr_cpu", "liqe_cpu",
           "clip_i_cpu", "csd_cpu", "csd_top1", "nr_r03_target_style_score", "nr_r03_selectivity")
HIGHER = {"dino_mix": True, "dino_cls": True, "lpips_cpu": False, "official_topiq_nr_cpu": True,
          "liqe_cpu": True, "clip_i_cpu": True, "csd_cpu": True, "csd_top1": True,
          "nr_r03_target_style_score": True, "nr_r03_selectivity": True}


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def fnum(row, key):
    value = row.get(key, "")
    return float(value) if str(value).strip() != "" else float("nan")


ROWS_DATA = json.loads(ROWS.read_text())


def main():
    rows = read(POINTS)
    print(f"{len(rows)} evaluated images")
    tags = sorted({row["tag"] for row in rows})
    sources = sorted({row["source"] for row in rows})
    print("tags", tags, "sources", sources)
    missing = [key for key in METRICS if any(str(row.get(key, "")).strip() == "" for row in rows)]
    print("metrics with missing values:", missing)
    # two-level equal weight: mean over styles per source, then mean over sources
    table = {}
    for tag in tags:
        per_source = defaultdict(list)
        for row in rows:
            if row["tag"] == tag:
                per_source[row["source"]].append(fnum(row, METRICS[0]))
        for metric in METRICS:
            buckets = defaultdict(list)
            for row in rows:
                if row["tag"] == tag:
                    buckets[row["source"]].append(fnum(row, metric))
            if any(not buckets[source] for source in sources):
                continue
            table.setdefault(tag, {})[metric] = (
                statistics.fmean(statistics.fmean(values) for values in buckets.values()),
                statistics.pstdev([statistics.fmean(values) for values in buckets.values()]))

    width = 30
    print(f"\n{'metric':32s}" + "".join(f"{tag:>{width}}" for tag in tags) + f"{'R005-R_text':>16}")
    verdicts = {}
    for metric in METRICS:
        line = f"{metric:32s}"
        for tag in tags:
            cell = table.get(tag, {}).get(metric)
            line += f"{'--':>{width}}" if cell is None else f"{cell[0]:.6f}±{cell[1]:.6f}".rjust(width)
        delta = ""
        if "R005" in table and "R_text" in table:
            a = table["R005"].get(metric)
            b = table["R_text"].get(metric)
            if a and b:
                value = a[0] - b[0]
                better = (value > 0) == HIGHER[metric] and value != 0
                delta = f"{value:+.6f}"
                verdicts[metric] = dict(delta=value, better=bool(better),
                                        r005=a[0], r_text=b[0])
        print(line + f"{delta:>16}")

    print("\nPhase 0 release criteria (A6 handoff section 3):")
    ok = True
    for tag, cap, minimum in (("R005", 245, 32), ("R0075", 368, 100), ("R010", 491, 200)):
        packets = [row for row in ROWS_DATA if row["tag"] == tag]
        worst = max(row["installed_bytes"] for row in packets)
        least = min(row["nonzero_coefficients"] for row in packets)
        zero = all(row["max_abs_error"] == 0 for row in packets)
        good = worst <= cap and least >= minimum and zero
        ok &= good
        print(f"  {'PASS' if good else 'FAIL'} {tag}: installed_max={worst}<={cap} "
              f"nonzero_min={least}>={minimum} max_abs_error==0 -> {zero} "
              f"({len(packets)} streams)")
    text_packets = [row for row in ROWS_DATA if row["tag"] == "R_text"]
    zero_ok = all(row["offset"] == 0 and row["installed_bytes"] <= 145 for row in text_packets)
    ok &= zero_ok
    print(f"  {'PASS' if zero_ok else 'FAIL'} R_text: offset==0 and installed<=145 "
          f"({len(text_packets)} streams)")

    gate = {}
    for metric in ("dino_mix", "lpips_cpu", "clip_i_cpu", "official_topiq_nr_cpu",
                   "nr_r03_target_style_score"):
        if metric in verdicts:
            gate[metric] = verdicts[metric]
    content_wins = sum(1 for value in gate.values() if value["better"])
    print(f"\nR005 beats R_text on {content_wins}/{len(gate)} reported axes")
    for metric, value in gate.items():
        print(f"  {'better' if value['better'] else 'worse ':7s} {metric:28s} "
              f"{value['delta']:+.6f}  (R005 {value['r005']:.6f} vs R_text {value['r_text']:.6f})")
    primary = gate.get("dino_mix", {}).get("better", False)
    print(f"\nPRIMARY GATE (dino_mix R005 > R_text): {'PASS' if primary else 'FAIL'}")
    json.dump(dict(table=table, verdicts=verdicts, primary_pass=bool(primary), packets_ok=bool(ok)),
              open("/root/a6/work/evaluation/phase0_gate.json", "w"), indent=2, default=str)


if __name__ == "__main__":
    main()
