"""Conditional Stage 2 pilot decision with paired training and schedule contrasts."""
import argparse
import itertools
import json
from pathlib import Path
from statistics import fmean

from pilot import (FR, FROZEN, KEYS, LIMITS, RATES, SCHEMES, SOURCES, STYLES,
                   atomic, backup_schedule, compare, number, panel, profile, read, sha)

ARMS = ("T1_beta25_80s", "T2_beta25_relaxed")
CAPS = {tag: int(int(tag[1:])/1000 * 393216/8) for tag in RATES[1:]}


def check(test, message):
    if not test:
        raise ValueError(message)


def table(path, scheme):
    points = read(path)
    receipt = json.loads(path.with_suffix(".receipt.json").read_text())
    check(receipt["scores_sha256"] == sha(path), f"stale score receipt {path}")
    check(all(r["scheme"] == scheme for r in points), f"unexpected schedule in {path}")
    return panel(points, (*FR, *LIMITS, *FROZEN, "installed_bpp", "first_use_bpp"))


def receipt(row):
    p = Path(row["receipt"])
    r = json.loads(p.read_text())
    check(r["output_sha256"] == row["image_sha256"] == sha(row["image"]), f"stale PNG {p}")
    check(all(r[k]==row[k] for k in ("tag","source","style","scheme")), f"render metadata {p}")
    check(r["max_abs_error"] == 0, f"nonzero decode error {p}")
    for mode in ("installed","first_use"):
        check(r[mode+"_bytes"]*8/393216 == r[mode+"_bpp"] == number(row,mode+"_bpp"), f"rate {p}")
    return r


def validate_arm(arm, root, refs, methods):
    inventory = json.loads((root/"prepared.json").read_text())
    prepared = {tuple(r[k] for k in ("source","style","tag")): r for r in inventory}
    check(len(inventory) == len(prepared), "duplicate training packet")
    expected = {k for k in KEYS if k[2] != "R_text"}
    check(set(prepared) == expected, "incomplete Stage 2 packets")
    diagnostics = {}
    for s,t in itertools.product(SOURCES,RATES[1:]):
        v = json.loads((root/"fit"/f"{s}-{t}"/"verification.json").read_text())
        check(v["arm"] == arm and 0 < v["installed_bytes"] <= v["cap_bytes"] == CAPS[t] and
              v["max_abs_error"] == 0, f"Stage 2 cap/decode check {s}-{t}")
        d = v["onestep_z0_diagnostic"]
        check(d["t"] == 1 and number(d,"mse") >= 0 and abs(number(d,"cosine_similarity")) <= 1.000001,
              "invalid one-step diagnostic")
        diagnostics[f"{s}-{t}"] = d
        for y in STYLES:
            pkt = prepared[s,y,t]
            check(pkt["installed_bytes"]==v["installed_bytes"] and
                  pkt["content_frame_sha256"]==v["content_sha256"], "unbound fit to packet")
            for kind, field, digest in (("installed","stream","input_sha256"),
                                        ("first_use","first_use_stream","first_use_sha256")):
                path = (root/pkt[field]).resolve(strict=True)
                path.relative_to(root.resolve())
                check(path.stat().st_size == pkt[kind+"_bytes"] and sha(path)==pkt[digest], "wire mismatch")
    for schedule, points in methods.items():
        ref = refs[schedule]
        for key,r in points.items():
            baseline = ref[key]
            a, b = receipt(r), receipt(baseline)
            check(r["reference_sha256"] == baseline["reference_sha256"] and a["schedule"] == b["schedule"]
                  and a["style_sha256"] == b["style_sha256"] and a["seed"] == b["seed"]
                  and a["used_sigmas"] == b["used_sigmas"], f"unpaired render {key}")
            if key[2] == "R_text":
                check(all(a[k]==b[k] for k in ("input_sha256","first_use_sha256","output_sha256")),
                      f"unmatched caption-only anchor: {key}")
            else:
                pkt = prepared[key]
                check(all(a[k]==pkt[k] for k in ("input_sha256","first_use_sha256","theta_sha256",
                              "installed_bytes","first_use_bytes")), f"unmatched training packet: {key}")
        for s,y in itertools.product(SOURCES,STYLES):
            bpp = [number(points[s,y,t],"installed_bpp") for t in RATES]
            check(all(a < b for a,b in zip(bpp,bpp[1:])), f"rate inversion: {arm}/{s}/{y}")
    return diagnostics


def contrast(arm, baseline):
    return {t:{m:fmean(arm[s][t][m]-baseline[s][t][m] for s in SOURCES) for m in FR}
            for t in ("R015","R_text","R120")} | {
        "guardrails":{m:fmean(arm[s]["guardrails"][m]-baseline[s]["guardrails"][m] for s in SOURCES)
                      for m in LIMITS}}


def measured_rates(points):
    return {t:fmean(number(points[s,y,t],"installed_bpp") for s,y in itertools.product(SOURCES,STYLES))
            for t in RATES}


def rate_slopes(points):
    # Per-image paired endpoint secants at observed installed bpp, then equal-source mean.
    result = {}
    for start in ("R015","R_text","R120"):
        values = {m:[] for m in FR}
        for s,y in itertools.product(SOURCES,STYLES):
            low,high = points[s,y,start],points[s,y,"R220"]
            span = number(high,"installed_bpp")-number(low,"installed_bpp")
            check(span>0, "nonpositive observed bitrate span")
            for m,sign in FR.items():
                values[m].append(0.01*sign*(number(high,m)-number(low,m))/span)
        result[start] = {m:fmean(v) for m,v in values.items()}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage1",type=Path,default=Path("/root/a7/stage1_pilot"))
    p.add_argument("--stage2",type=Path,default=Path("/root/a7/stage2"))
    a = p.parse_args()
    trigger_path = a.stage1/"stage1_gate_comparison.json"
    trigger = json.loads(trigger_path.read_text())
    check(trigger["next_stage"] == 2 and trigger["rows"] == 360 and trigger["selected"] is None and
          set(trigger["schemes"])==set(SCHEMES[1:]) and not any(r["passed"] for r in trigger["schemes"].values()),
          "Stage 1 has not released Stage 2")
    selected = backup_schedule(trigger["schemes"])
    check(trigger["stage2_schedule"] == selected,"unexpected backup schedule")
    static = SCHEMES[0]
    refs, profiles, paths = {}, {}, {}
    for name in (static, selected):
        path = a.stage1/name/"scores.csv"
        digest = sha(path)
        check(trigger["input_sha256"][f"scores.csv:{name}"] == digest, "stale Stage 1 reference")
        if name == static:
            eq = json.loads((a.stage1/"s0_equivalence.json").read_text())
            check(eq["passed"] and eq["input_sha256"]==digest,"S0 equivalence mismatch")
        refs[name] = table(path,name)
        profiles[name], _ = profile(refs[name])
        paths[name] = digest
    results, diagnostics, combined = {}, {}, []
    for arm in ARMS:
        tables, stats = {}, {}
        for name in (static,selected):
            label = arm+"__"+name
            path = a.stage2/arm/"render"/label/"scores.csv"
            tables[name] = table(path,label)
            stats[name], conflicts = profile(tables[name])
            paths[label] = sha(path)
            results[label] = dict(**compare(stats[name],profiles[static]), style_conflict=conflicts,
                                  training_at_same_schedule=contrast(stats[name],profiles[name]))
            results[label]["mean_installed_bpp"] = measured_rates(tables[name])
            results[label]["fr_gain_per_0_01_installed_bpp"] = rate_slopes(tables[name])
            combined.extend(tables[name].values())
        diagnostics[arm] = validate_arm(arm,a.stage2/arm,refs,tables)
        results[arm+"__"+selected]["schedule_after_training"] = contrast(stats[selected],stats[static])
    passing = [k for k,v in results.items() if v["passed"]]
    winner = max(passing,key=lambda n:results[n]["gains"]["R015"]["psnr_db"], default=None)
    atomic(a.stage2/"pilot_all_metrics.csv",combined)
    atomic(a.stage2/"stage2_gate_comparison.json",dict(rows=len(combined), trigger_sha256=sha(trigger_path),
           input_sha256=paths, schedule_before_training=contrast(profiles[selected],profiles[static]),
           stage1_schedule=selected, stage1_mean_installed_bpp=measured_rates(refs[static]),
           stage1_fr_gain_per_0_01_installed_bpp={n:rate_slopes(points) for n,points in refs.items()},
           outcomes=results, diagnostics=diagnostics, selected=winner,
           passed=bool(winner), selected_arm=winner.split("__")[0] if winner else None,
           selected_scheme=winner.split("__")[1] if winner else None,
           prepared_sha256={arm:sha(a.stage2/arm/"prepared.json") for arm in ARMS},
           next_stage=3 if winner else None, stop_reason=None if winner else "no tested combination passed"))


if __name__ == "__main__":
    main()
