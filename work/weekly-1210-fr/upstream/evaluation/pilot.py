"""A7 pilot gates. All decisions use the complete, balanced, paired pilot."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile

SCHEMES = ("S0_baseline", "S1_early_content_ramp", "S2_early_neutral_prompt",
           "S3_heavy_early_anchor", "S4_front_loaded_sigmas", "S4b_dense_early_sigmas")
SOURCES = ("kodim03", "kodim13", "kodim23")
STYLES = ("Oil_Painting", "Vector", "Origami", "Rick_Morty")
RATES = ("R_text", "R015", "R055", "R120", "R220")
KEYS = tuple(itertools.product(SOURCES, STYLES, RATES))
FR = {"psnr_db": 1, "ssim": 1, "lpips_cpu": -1, "dino_mix": 1}
LIMITS = {"nr_r03_target_style_score": 0.02, "csd_top1": 0.03,
          "official_topiq_nr_cpu": 0.02, "liqe_cpu": 0.15}
FROZEN = ("clip_i_cpu", "csd_cpu", "ms_ssim", "dists")


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            if path.suffix == ".csv":
                writer = csv.DictWriter(f, fieldnames=list(value[0]))
                writer.writeheader()
                writer.writerows(value)
            else:
                json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
                f.write("\n")
            f.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def sha(path):
    with open(path, "rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def number(row, field):
    value = float(row[field])
    if not math.isfinite(value):
        raise ValueError((field, value))
    return value


def panel(rows, fields=(), archive=False):
    table = {}
    for r in rows:
        key = tuple(r[col] for col in ("source", "style", "tag"))
        if archive and key not in KEYS:
            continue
        if key in table:
            raise ValueError(f"duplicate cell {key}")
        for field in fields:
            number(r, field)
        table[key] = r
    if set(table) != set(KEYS):
        raise ValueError(f"panel missing {set(KEYS)-set(table)}; extra {set(table)-set(KEYS)}")
    return table


def equivalence(args):
    frozen = panel(read(args.scores), ("psnr_db", "dino_mix"))
    manifest = panel(read(args.manifest))
    for key, r in frozen.items():
        if r["scheme"] != SCHEMES[0] or manifest[key]["scheme"] != SCHEMES[0]:
            raise ValueError("equivalence requires the S0 panel")
        if r["image_sha256"] != sha(manifest[key]["image"]):
            raise ValueError(f"stale S0 image: {key}")
    archives = {k: panel(read(p), (k,), archive=True) for k, p in
                [("psnr_db", args.archive_fr), ("dino_mix", args.archive_frozen)]}
    fr_archive = archives["psnr_db"]
    same_bytes = 0
    for key, row in frozen.items():
        if row["reference_sha256"] != fr_archive[key]["reference_sha256"]:
            raise ValueError(f"comparison uses a different reference: {key}")
        same_bytes += row["image_sha256"] == fr_archive[key]["image_sha256"]
    delta = {m: [number(frozen[k], m) - number(a[k], m) for k in KEYS] for m, a in archives.items()}
    means = {m: fmean(v) for m, v in delta.items()}
    report = dict(rows=len(KEYS), byte_identical_pngs=same_bytes, mean_difference=means,
                  max_absolute_difference={m: max(map(abs, v)) for m,v in delta.items()},
                  passed=abs(means["psnr_db"]) < 0.15 and abs(means["dino_mix"]) < 0.005,
                  input_sha256=sha(args.scores), manifest_sha256=sha(args.manifest),
                  archive_sha256={"psnr_db":sha(args.archive_fr), "dino_mix":sha(args.archive_frozen)})
    atomic(args.output, report)
    return report["passed"]


def profile(table):
    statistics = {}
    for s in SOURCES:
        def metric(style, rate, m):
            return number(table[s, style, rate], m)
        data = {}
        for start in ("R_text", "R015", "R120"):
            data[start] = {m: direction * fmean(metric(y, "R220", m) - metric(y, start, m)
                                                 for y in STYLES) for m, direction in FR.items()}
        data["adjacent_psnr_win"] = fmean(metric(y, hi, "psnr_db") > metric(y, lo, "psnr_db")
                                           for y in STYLES for lo,hi in zip(RATES, RATES[1:]))
        data["guardrails"] = {m: fmean(metric(y,t,m) for y in STYLES for t in RATES) for m in LIMITS}
        statistics[s] = data
    # The published conflict denominator is DINO-improving pairs.
    improving = [(s,y,l,h) for s in SOURCES for y in STYLES for l,h in itertools.combinations(RATES,2)
                 if number(table[s,y,h],"dino_mix") > number(table[s,y,l],"dino_mix")]
    score = "nr_r03_target_style_score"
    conflicts = sum(number(table[s,y,h],score) < number(table[s,y,l],score) for s,y,l,h in improving)
    return statistics, {"pairs": len(improving), "conflicts": conflicts,
                        "fraction": conflicts / len(improving) if improving else None}


def paired_ci(vals):
    # Exact empirical cluster bootstrap distribution for three sources (3**3 draws).
    draws = sorted(fmean(x) for x in itertools.product(vals, repeat=3))
    return [draws[math.ceil(q * len(draws)) - 1] for q in (0.025, 0.975)]


def compare(arm, base):
    gains, counts = {}, {}
    for start in ("R_text", "R015", "R120"):
        gains[start] = {m: fmean(arm[s][start][m] for s in SOURCES) for m in FR}
        counts[start] = sum(gains[start][m] > fmean(base[s][start][m] for s in SOURCES) for m in FR)
    guard_delta = {m: fmean(arm[s]["guardrails"][m] - base[s]["guardrails"][m] for s in SOURCES)
                   for m in LIMITS}
    psnr_delta = [arm[s]["R015"]["psnr_db"] - base[s]["R015"]["psnr_db"] for s in SOURCES]
    win_delta = [arm[s]["adjacent_psnr_win"] - base[s]["adjacent_psnr_win"] for s in SOURCES]
    psnr_ci, win_ci = paired_ci(psnr_delta), paired_ci(win_delta)
    gates = dict(endpoints=all(counts[t] >= 3 for t in ("R_text", "R015")),
                 psnr=psnr_ci[0] > 0 and (gains["R015"]["psnr_db"] >= 1.2 or win_ci[0] > 0),
                 high_rate=gains["R120"]["psnr_db"] > 0,
                 **{m: guard_delta[m] >= -limit - 1e-12 for m,limit in LIMITS.items()})
    return dict(gains=gains, improved_metric_counts=counts, guardrail_differences=guard_delta,
                adjacent_psnr_win_fraction=fmean(arm[s]["adjacent_psnr_win"] for s in SOURCES),
                paired_psnr_gain_ci95=psnr_ci, paired_adjacent_win_difference_ci95=win_ci,
                checks=gates, passed=all(gates.values()))


def backup_schedule(results):
    # Predeclared selection for the conditional training experiment.
    return max(SCHEMES[1:], key=lambda name: (
        sum(results[name]["checks"][m] for m in LIMITS),
        sum(results[name]["improved_metric_counts"][t] for t in ("R_text", "R015")),
        results[name]["gains"]["R015"]["psnr_db"]))


def gate(args):
    receipt = json.loads(args.equivalence.read_text())
    panels, raw = {}, []
    for path in args.scores:
        rows = read(path)
        names = {r["scheme"] for r in rows}
        if len(names) != 1:
            raise ValueError("expected one scheme per scores CSV")
        name = names.pop()
        if name in panels:
            raise ValueError(f"duplicate scheme {name}")
        if name == SCHEMES[0] and (receipt["passed"] is not True or receipt["input_sha256"] != sha(path)):
            raise ValueError("S0 table lacks matching equivalence receipt")
        panels[name] = panel(rows, (*FR, *LIMITS, *FROZEN, "installed_bpp"))
        raw.extend(rows)
    if set(panels) != set(SCHEMES):
        raise ValueError("all six preregistered schemes required")
    for table in panels.values():
        for key, row in table.items():
            if number(row,"installed_bpp") != number(panels[SCHEMES[0]][key],"installed_bpp"):
                raise ValueError(f"bitrate mismatch: {key}")
        for s,y in itertools.product(SOURCES,STYLES):
            rates = [number(table[s,y,t],"installed_bpp") for t in RATES]
            if any(hi <= lo for lo,hi in zip(rates,rates[1:])):
                raise ValueError(f"non-increasing measured bitrate at {s}, {y}")
    profiles = {n: profile(panels[n]) for n in SCHEMES}
    result = {n: dict(**compare(profiles[n][0], profiles[SCHEMES[0]][0]),
                      style_conflict=profiles[n][1]) for n in SCHEMES[1:]}
    passing = [n for n in result if result[n]["passed"]]
    winner = max(passing, key=lambda n: result[n]["gains"]["R015"]["psnr_db"], default=None)
    atomic(args.output.parent / "pilot_all_metrics.csv", raw)
    atomic(args.output, dict(rows=len(raw), schemes=result, baseline=profiles[SCHEMES[0]][0],
                             baseline_style_conflict=profiles[SCHEMES[0]][1], selected=winner,
                             next_stage=3 if winner else 2, stage2_schedule=None if winner else backup_schedule(result),
                             input_sha256={p.name+":"+read(p)[0]["scheme"]:sha(p) for p in args.scores},
                             ci_method="exact empirical 3-source cluster bootstrap; pilot screening only"))
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("equivalence")
    for opt in ("scores","manifest","archive-fr","archive-frozen","output"):
        e.add_argument("--"+opt, required=True, type=Path)
    g = sub.add_parser("gate")
    g.add_argument("--scores", required=True, nargs="+", type=Path)
    g.add_argument("--equivalence", required=True, type=Path)
    g.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    return 0 if (equivalence(a) if a.command == "equivalence" else gate(a)) else 2


if __name__ == "__main__":
    raise SystemExit(main())
