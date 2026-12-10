"""Exploratory rate-independent per-style receiver, cross-fitted by source."""
import itertools
import csv
import json
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "upstream/evaluation"))
import pilot

archive = ROOT / "upstream/stage1_pilot"
out = ROOT.parents[1] / "results/weekly-1210-fr"
arms = []
for name in pilot.SCHEMES[:2]:
    path = archive / name / "scores.csv"
    digest = json.loads((archive / "stage1_gate_comparison.json").read_text())["input_sha256"]
    assert pilot.sha(path) == digest["scores.csv:" + name]
    arms.append(pilot.panel(pilot.read(path), (*pilot.FR, *pilot.LIMITS)))
for k in pilot.KEYS:
    assert all(arms[0][k][col] == arms[1][k][col] for col in ("reference_sha256", "installed_bpp", "first_use_bpp"))

def choose(train, style):
    """Enable S1 only for styles meeting original guards on training sources and improving endpoint gain."""
    def delta(source, rate, metric):
        key = source, style, rate
        return float(arms[1][key][metric]) - float(arms[0][key][metric])
    passes = all(mean(delta(s,t,m) for s,t in itertools.product(train,pilot.RATES)) >= -lim - 1e-12
                 for m,lim in pilot.LIMITS.items())
    improves = mean(delta(s,"R220","psnr_db") - delta(s,"R015","psnr_db") for s in train) > 0
    return int(passes and improves)

baseline = pilot.profile(arms[0])[0]
report = {}
for label in ("cross_fitted", "fitted_all"):
    table = {}
    rules = {}
    for source in pilot.SOURCES:
        train = [s for s in pilot.SOURCES if s != source or label == "fitted_all"]
        rules[source] = {style: choose(train,style) for style in pilot.STYLES}
        for style,rate in itertools.product(pilot.STYLES,pilot.RATES):
            key = source,style,rate
            table[key] = arms[rules[source][style]][key]
    profile,conflict = pilot.profile(table)
    report[label] = dict(rules=rules, conflict=conflict, **pilot.compare(profile,baseline))
    out.mkdir(parents=True, exist_ok=True)
    with (out / (label+".csv")).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(next(iter(table.values()))))
        writer.writeheader()
        writer.writerows(table.values())
(out/"routing_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
