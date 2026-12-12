"""Check frozen paired development scores and select at most one holdout schedule."""
import argparse
import csv
from hashlib import sha256
from itertools import product
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean

from route_a_render import DEV_RATES, DEV_SOURCES, HOLDOUT_RATES, HOLDOUT_SOURCES, SCHEDULES


STYLES = ("Oil_Painting", "Vector", "Origami", "Rick_Morty")
FR = {"psnr_db": 1, "dino_mix": 1, "lpips_cpu": -1, "ssim": 1, "ms_ssim": 1,
      "ms_ssim_rgb": 1, "dists": -1}
FLOORS = {"nr_r03_target_style_score": -.02, "csd_top1": -.03, "official_topiq_nr_cpu": -.02, "liqe_cpu": -.15}
SELECT = ("psnr_db", "dino_mix", "lpips_cpu")


def load(path, expected):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    panel = {(r["source"], r["tag"], r["style"]): r for r in rows}
    if len(rows) != len(panel) or panel.keys() != expected:
        raise ValueError(f"Expected the exact {len(expected)}-cell panel: {path}")
    return panel


def number(row, metric):
    value = float(row[metric])
    if not isfinite(value):
        raise ValueError(f"Nonfinite metric: {metric}")
    return value


def verify_pair(panel, baseline, frozen_wire):
    for key, row in panel.items():
        other = baseline[key]
        if row["reference_sha256"] != other["reference_sha256"]:
            raise ValueError(f"Different reference bytes at {key}")
        if frozen_wire or key[1] == "R_text":
            for field in ("installed_bpp", "first_use_bpp"):
                if not isclose(number(row, field), number(other, field), rel_tol=0, abs_tol=1e-12):
                    raise ValueError(f"Different matched packet rate at {key}: {field}")
            if row.get("input_sha256") and other.get("input_sha256") and row["input_sha256"] != other["input_sha256"]:
                raise ValueError(f"Different matched packet at {key}")


def summarize(panel, sources, rates):
    means = {m: fmean(number(row, m) for row in panel.values()) for m in (*FR, *FLOORS)}
    adjacent_rates = rates if rates == HOLDOUT_RATES else rates[1:]
    edges = tuple(zip(adjacent_rates, adjacent_rates[1:]))
    endpoints = {}
    wins = {}
    for metric, direction in FR.items():
        def diff(source, style, lo, hi):
            return direction * (number(panel[source, hi, style], metric) - number(panel[source, lo, style], metric))

        endpoints[metric] = fmean(diff(s, st, "R015", "R220") for s, st in product(sources, STYLES))
        wins[metric] = fmean(diff(s, st, lo, hi) > 0
                             for s, st, (lo, hi) in product(sources, STYLES, edges))
    return dict(mean=means, favorable_endpoint_gain=endpoints, adjacent_win_rate=wins)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("early", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--candidate", action="append", nargs=2, metavar=("SCHEME", "CSV"), default=[])
    p.add_argument("--check-baselines", action="store_true")
    p.add_argument("--holdout-gate", type=Path)
    a = p.parse_args()
    candidates = {name: Path(path) for name, path in a.candidate}
    winner = json.loads(a.holdout_gate.read_bytes()).get("winner") if a.holdout_gate else None
    e_schemes = {name for name in SCHEDULES if name.startswith("E")}
    schemes = {winner} if a.holdout_gate and winner in e_schemes else e_schemes
    if a.holdout_gate and (winner not in schemes or a.check_baselines):
        p.error("Holdout comparison requires a named development winner")
    valid_panel = candidates.keys() == schemes if a.holdout_gate else schemes <= candidates.keys() <= SCHEDULES.keys()
    if len(candidates) != len(a.candidate) or (not valid_panel and not a.check_baselines):
        p.error("Supply the required candidate scheme(s) exactly once")
    if a.check_baselines and candidates:
        p.error("--check-baselines takes only the S0 and Early panels")
    paths = {"S0_baseline": a.baseline, "Early_content_only": a.early, **candidates}
    sources, rates = (HOLDOUT_SOURCES, HOLDOUT_RATES) if a.holdout_gate else (DEV_SOURCES, DEV_RATES)
    expected = set(product(sources, rates, STYLES))
    tables = {name: load(path, expected) for name, path in paths.items()}
    base = tables["S0_baseline"]
    stats = {name: summarize(table, sources, rates) for name, table in tables.items()}
    qualified = []
    for name, table in tables.items():
        verify_pair(table, base, not name.startswith("T2__"))
        row = stats[name]
        row["guardrail_delta_vs_s0"] = {
            m: fmean(number(table[key], m) - number(base[key], m) for key in expected) for m in FLOORS
        }
        row["guardrail_pass"] = {m: row["guardrail_delta_vs_s0"][m] >= floor for m, floor in FLOORS.items()}
        row["endpoint_delta_vs_early"] = {
            m: row["favorable_endpoint_gain"][m] - stats["Early_content_only"]["favorable_endpoint_gain"][m]
            for m in SELECT
        }
        if name.startswith("E") and name != "Early_content_only":
            row["minimum_gate_pass"] = (all(row["guardrail_pass"].values())
                                        and min(row["endpoint_delta_vs_early"].values()) > 0)
            if row["minimum_gate_pass"]:
                qualified.append(name)
    qualified.sort(key=lambda name: tuple(-stats[name]["endpoint_delta_vs_early"][m] for m in SELECT) + (name,))
    report = dict(population="holdout" if a.holdout_gate else "development",
                  winner=qualified[0] if qualified and not a.holdout_gate else None, qualified=qualified, rows_per_scheme=len(base),
                  policy="Four mean guardrails vs S0; strict endpoint improvements vs Early in PSNR, DINO, LPIPS. "
                         "Ties among qualified schedules resolved by PSNR, DINO, LPIPS gain, then name.",
                  missing_optional_t2=sorted(name for name in SCHEDULES
                                             if name.startswith("T2__") and name not in candidates)
                  if not a.holdout_gate else [],
                  panels=stats, score_sha256={k: sha256(v.read_bytes()).hexdigest() for k, v in paths.items()})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()



