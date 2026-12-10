"""Retrospective no-reference receiver selection using paired, physically rendered outputs."""
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"upstream/evaluation"))
import pilot

archive=ROOT/"upstream/stage1_pilot"
baseline=pilot.panel(pilot.read(archive/"S0_baseline/scores.csv"))
assert json.loads((archive/"s0_equivalence.json").read_bytes())["input_sha256"]==pilot.sha(archive/"S0_baseline/scores.csv")
out=ROOT.parents[1]/"results/weekly-1210-fr/receiver-fallback"
out.mkdir(parents=True,exist_ok=True)
stats={}
for name in ("S1_half_amplitude","Early_content_only"):
    path=ROOT/"scores"/name/"scores.csv"
    assert json.loads(path.with_suffix(".receipt.json").read_bytes())["scores_sha256"]==pilot.sha(path)
    candidate=pilot.panel(pilot.read(path))
    chosen={}
    rows=[]
    for k in pilot.KEYS:
        a,b=baseline[k],candidate[k]
        for field in ("reference_sha256","installed_bpp","first_use_bpp"):
            assert a[field]==b[field]
        # Both scores come from the receiver's target-style NR head. The rule never reads the source,
        # rate, other candidates' FR scores, or CSD. The tolerance was the archived R03 guardrail.
        retain=float(b["nr_r03_target_style_score"])>=float(a["nr_r03_target_style_score"])-0.02
        chosen[k]=b if retain else a
        rows.append(dict(source=k[0],style=k[1],tag=k[2],selection=chosen[k]["scheme"],
                         selected_sha256=chosen[k]["image_sha256"],
                         s0_r03=a["nr_r03_target_style_score"],candidate_r03=b["nr_r03_target_style_score"]))
    with (out/(name+".csv")).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    prof,conflict=pilot.profile(chosen)
    stats[name]=dict(**pilot.compare(prof,pilot.profile(baseline)[0]),source_profiles=prof,
                     conflict=conflict,static_fallbacks=sum(r["selection"]=="S0_baseline" for r in rows))
(out/"results.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
for name,d in stats.items():
    print(name,d["static_fallbacks"],d["gains"]["R015"]["psnr_db"],d["adjacent_psnr_win_fraction"],d["guardrail_differences"],d["checks"])
