"""Extend the qualified five-rate confirmation to its full twelve-rate grid."""
from itertools import product
import json
from statistics import fmean
import subprocess
import sys
import time

import score_confirmation as c

EARLY = "Early_content_only"
EXTRA = "Early_content_only_extra_rates"
FULL_RATES = ("R_text", "R005", "R0075", "R010", "R015", "R020", "R035",
              "R055", "R080", "R120", "R160", "R220")
FIVE_RATES = c.pilot.RATES
EXTRA_RATES = tuple(rate for rate in FULL_RATES if rate not in FIVE_RATES)
EDGES = tuple(zip(FULL_RATES, FULL_RATES[1:]))
ADJACENT_METRICS = {**c.pilot.FR, "ms_ssim": 1, "dists": -1, "ms_ssim_rgb": 1}
OUTPUT_METRICS = (*c.FROZEN_FIELDS, "ms_ssim", "dists", "ms_ssim_rgb")


def keys(rates):
    c.pilot.RATES = rates
    c.KEYS = c.pilot.KEYS = tuple(product(c.SOURCES, c.pilot.STYLES, rates))
    return c.KEYS


def pinned_s0_extra(archive, wire, root):
    verified = {}
    for key in c.KEYS:
        source, style, rate = key
        image = root / f"{source}-{rate}" / f"{style}.png"
        pin = archive[key]
        c.ensure(c.pilot.sha(image) == pin["image_sha256"], ("Archived extra S0 PNG mismatch", key))
        item = wire[key]
        c.ensure(c.pilot.number(item, "max_abs_error") == 0, ("Extra S0 wire error", key))
        for prefix in ("installed", "first_use"):
            label = prefix + "_bpp"
            c.ensure(c.number_matches(pin[label], item[label]), ("Extra S0 packet bpp", label, key))
            c.ensure(c.number_matches(item[label], float(item[prefix + "_bytes"]) * 8 / 393216),
                     ("Extra S0 packet byte count", label, key))
        verified[key] = {field: item[field] for field in c.WIRE}
    return verified


def bind_rgb_replay(archive):
    path = c.WORK / "upstream/stage0/baseline_12rate_fr_full.csv"
    replay = c.pilot.panel(c.pilot.read(path), archive=True)
    differences = {m: [] for m in ("psnr_db", "ssim", "ms_ssim", "dists")}
    for key in c.KEYS:
        a, b = archive[key], replay[key]
        for field in ("image_sha256", "reference_sha256"):
            c.ensure(a[field] == b[field], ("Archived RGB replay hash mismatch", key, field))
        for field in ("installed_bpp", "first_use_bpp"):
            c.ensure(c.number_matches(a[field], b[field]), ("Archived RGB replay bpp mismatch", key, field))
        a["ms_ssim_rgb"] = b["ms_ssim_rgb"]
        for field, values in differences.items():
            values.append(c.pilot.number(b, field) - c.pilot.number(a, field))
    return { "sha256": c.pilot.sha(path), "rows": len(replay),
             "replayed_minus_archive": {m: {"min": min(v), "max": max(v), "max_abs": max(map(abs,v))}
                                         for m, v in differences.items()} }

def analyze(archive, early, wiring, provenance, out):
    routes = {name: {} for name in ("S0", "Early", "R03_fallback")}
    choices = []
    for k in c.KEYS:
        a, b = archive[k], early[k]
        retain = c.pilot.number(b, c.R03) >= c.pilot.number(a, c.R03) - c.TOLERANCE
        for route, row in zip(routes, (a, b, b if retain else a)):
            routes[route][k] = row
        choices.append(dict(source=k[0], style=k[1], tag=k[2], installed_bpp=a["installed_bpp"],
                            first_use_bpp=a["first_use_bpp"], reference_sha256=a["reference_sha256"],
                            selection="Early" if retain else "S0", s0_image_sha256=a["image_sha256"],
                            early_image_sha256=b["image_sha256"],
                            selected_image_sha256=routes["R03_fallback"][k]["image_sha256"],
                            **wiring[k],
                            **{f"{n}_{m}": tab[k][m] for n, tab in routes.items() for m in OUTPUT_METRICS}))
    base = c.pilot.profile(archive)[0]
    summaries = {name: c.snapshot(table, base) for name, table in routes.items()}
    transitions, trajectories, edge_stats, rates = [], [], [], []
    for name, table in routes.items():
        for source, style in product(c.SOURCES, c.pilot.STYLES):
            wins = dict.fromkeys(ADJACENT_METRICS, 0)
            for low, high in EDGES:
                a, b = table[source, style, low], table[source, style, high]
                c.ensure(c.pilot.number(a, "installed_bpp") < c.pilot.number(b, "installed_bpp"),
                         ("Non-increasing actual bpp across nominal rate order", source, style, low, high))
                changes = {m: direction * (c.pilot.number(b, m) - c.pilot.number(a, m))
                           for m, direction in ADJACENT_METRICS.items()}
                for m, change in changes.items():
                    wins[m] += change > 0
                transitions.append(dict(route=name, source=source, style=style, low=low, high=high,
                                        low_installed_bpp=a["installed_bpp"],
                                        high_installed_bpp=b["installed_bpp"],
                                        **{f"{m}_improvement": change for m, change in changes.items()}))
            trajectories.append(dict(route=name, source=source, style=style,
                                     **{f"{m}_adjacent_wins": n for m, n in wins.items()},
                                     **{f"{m}_all11_strict": n == 11 for m, n in wins.items()}))
        for (low, high) in EDGES:
            selected = [r for r in transitions if r["route"] == name and (r["low"], r["high"]) == (low, high)]
            c.ensure(len(selected) == 12, "Unexpected adjacent interval count")
            edge_stats.append(dict(route=name, low=low, high=high, n=len(selected),
                                   **{f"{m}_wins": sum(r[f"{m}_improvement"] > 0 for r in selected)
                                      for m in ADJACENT_METRICS},
                                   **{f"{m}_mean_improvement": fmean(r[f"{m}_improvement"] for r in selected)
                                      for m in ADJACENT_METRICS}))
        for rate in FULL_RATES:
            rows = [table[s, y, rate] for s, y in product(c.SOURCES, c.pilot.STYLES)]
            rates.append(dict(route=name, tag=rate, n=len(rows),
                              **{m: fmean(c.pilot.number(r, m) for r in rows)
                                 for m in ("installed_bpp", "first_use_bpp", *OUTPUT_METRICS)}))
        summary = summaries[name]
        observed = [r for r in trajectories if r["route"] == name]
        summary.update(
            endpoint_gains={start: {m: direction * fmean(
                c.pilot.number(table[s, y, "R220"], m) - c.pilot.number(table[s, y, start], m)
                for s, y in product(c.SOURCES, c.pilot.STYLES))
                for m, direction in ADJACENT_METRICS.items()}
                for start in ("R_text", "R015", "R120")},
            adjacent_wins={m: int(sum(r[f"{m}_adjacent_wins"] for r in observed)) for m in ADJACENT_METRICS},
            all11_strict_trajectories={m: sum(r[f"{m}_all11_strict"] for r in observed) for m in ADJACENT_METRICS},
            absolute_means={m: fmean(c.pilot.number(r, m) for r in table.values()) for m in OUTPUT_METRICS},
            counts_by_source={s: {m: int(sum(r[f"{m}_adjacent_wins"] for r in observed if r["source"] == s))
                                  for m in ADJACENT_METRICS} for s in c.SOURCES})
    provenance.update(sources=c.SOURCES, rates=FULL_RATES, cells=len(c.KEYS), trajectories=12,
                      adjacent_pairs_per_route=132, fallback_count=sum(r["selection"] == "S0" for r in choices),
                      fallback_by_source={s: sum(r["source"] == s and r["selection"] == "S0" for r in choices)
                                          for s in c.SOURCES},
                      outcomes=summaries)
    for name, rows in (("paired_selection", choices), ("adjacent_pairs", transitions),
                       ("adjacent_intervals", edge_stats), ("strict_trajectories", trajectories),
                       ("metrics_by_rate", rates)):
        c.publish(out / f"{name}.csv", rows)
    c.publish(out / "results.json", provenance)


def main():
    five_output = c.OUT / EARLY
    five_result = json.loads((five_output / "results.json").read_bytes())
    c.ensure(any(five_result[name]["passed"] for name in ("candidate_only", "receiver_fallback")),
             "Five-rate panel did not qualify")
    five_inventory_path = c.DATA / EARLY / "manifest.csv"
    archive_rows = c.pilot.read(c.ARCHIVE)
    keys(FIVE_RATES)
    five_archive = c.pilot.panel(archive_rows, c.FROZEN_FIELDS, archive=True)
    five_inventory = c.materialized(five_inventory_path, EARLY, five_archive)
    five, _ = c.validate_score(five_output / "scores.csv", five_inventory_path, five_inventory)
    keys(EXTRA_RATES)
    extra_keys = set(c.KEYS)
    extra_archive = c.pilot.panel(archive_rows, c.FROZEN_FIELDS, archive=True)
    manifest = c.DATA / EXTRA / "manifest.csv"
    wire_path = c.DATA / "wire_audit_12rate.csv"
    root = c.DATA / "S0_baseline_extra_rates"
    pngs = [root / f"{s}-{t}" / f"{y}.png" for s, y, t in extra_keys]
    print("Waiting for 84 signed candidate cells and baseline PNG/wire evidence.", flush=True)
    while not (c.ready(manifest, EXTRA, 84) and wire_path.is_file() and all(p.is_file() for p in pngs)):
        time.sleep(15)
    wire = c.pilot.panel(c.pilot.read(wire_path), archive=True)
    s0_extra = pinned_s0_extra(extra_archive, wire, root)
    inventory = c.materialized(manifest, EXTRA, extra_archive)
    c.compare_packets(s0_extra, inventory)
    output = c.OUT / "twelve-rate"
    scores = output / "scores.csv"
    if not c.already_scored(manifest, scores):
        print("Scoring 84 verified extra-rate images.", flush=True)
        subprocess.run([sys.executable, "-B", str(c.HERE / "score_local.py"), "--manifest", str(manifest),
                        "--output", str(scores), "--reference-pins", str(c.WORK / "confirmation_pins.csv")], check=True)
    extra, scored = c.validate_score(scores, manifest, inventory)
    keys(FULL_RATES)
    archive = c.pilot.panel(archive_rows, c.FROZEN_FIELDS, archive=True)
    replay = bind_rgb_replay(archive)
    analyze(archive, {**five, **extra}, {k: {field: row[field] for field in c.WIRE}
                                      for k, row in {**five_inventory, **inventory}.items()},
            dict(archive_sha256=c.pilot.sha(c.ARCHIVE), archive_pngs_verified=144, s0_rgb_replay=replay,
                 extra_s0_wire_audit_sha256=c.pilot.sha(wire_path),
                 five_rate_results_sha256=c.pilot.sha(five_output / "results.json"),
                 extra_manifest_sha256=c.pilot.sha(manifest), extra_scores_sha256=c.pilot.sha(scores),
                 evaluation_bundle=scored["evalbundle"]), output)
    print(f"Wrote twelve-rate results: {output}", flush=True)


if __name__ == "__main__":
    main()




