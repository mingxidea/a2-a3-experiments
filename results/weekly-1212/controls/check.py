"""Cross-check the published tables, using the Python standard library."""
import csv
import math
from itertools import product
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def rows(name, count):
    with (HERE / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        data = list(csv.DictReader(f))
    if len(data) != count:
        raise ValueError(name)
    return data


def check(test, reason):
    if not test:
        raise ValueError(reason)


history = rows("history", 36)
tags = ("R120", "R160", "R220")
styles = ("Vector", "Rick_Morty", "Oil_Painting", "Origami")
grid = set(product(("kodim04", "kodim09", "kodim18"), styles, tags))
check({(x["source"], x["style"], x["tag"]) for x in history} == grid, "history grid")
for x in history:
    if x["source"] == "kodim04" and x["style"] in styles[:2]:
        expected = "1" if x["style"] == "Vector" else "0"
        check(all(x["CSD_"+a] == expected for a in ("S0","Early","E3")), "04 comparison")
    for m in ("PSNR_dB", "R03"):
        check(abs(float(x[m+"_E3_minus_S0"]) - float(x[m+"_Early_minus_S0"]) -
                  float(x[m+"_E3_minus_Early"])) < 1e-10, "delta identity")

# Replay uses E3 at all three high rates, so the published summaries must agree.
summary = rows("replay-metrics", 294)
for tag, base in product(tags, ("S0", "Early")):
    group = [x for x in history if x["tag"] == tag]
    for metric, field in (("psnr_db","PSNR_dB"), ("nr_r03_target_style_score","R03"), ("csd_top1","CSD")):
        expected, = [r for r in summary if r["rate_scope"] == tag and r["baseline"] == base and r["metric"] == metric]
        values = [(float(r["CSD_E3"])-float(r["CSD_"+base]) if field == "CSD"
                   else float(r[field+"_E3_minus_"+base])) for r in group]
        check(math.isclose(mean(values), float(expected["delta"]), abs_tol=1e-10), "history vs replay")

rates = rows("replay-rates", 12)
for k in ("installed_bpp_mean", "first_use_bpp_mean"):
    check(all(float(a[k]) < float(b[k]) for a,b in zip(rates, rates[1:])), k)
adj = rows("replay-adjacent", 36)
for r in adj:
    check(sum(int(r[f]) for f in ("up","ties","down")) == int(r["pairs"]), "adjacency counts")
for metric in ("psnr_db","dino_mix","lpips_cpu"):
    r = {x["arm"]:x for x in adj if x["scope"]=="content" and x["metric"]==metric}
    a,b = r["Replay"], r["Early"]
    passed = int(a["up"])>int(b["up"]) and float(a["worst_change"])>=float(b["worst_change"])
    print(metric, "Replay / Early", a["up"], b["up"], "pass", passed)
    check(not passed, metric)

stats = rows("codecs",90)
for tag, expected in (("R015",[15,7,8,120]), ("R020",[11,6,5,120])):
    actual = []
    for policy in ("near","fixed_near_cap","adaptive_near_cap","adaptive_cap"):
        block = [x for x in stats if x["tag"]==tag and x["policy"]==policy]
        check(len(block)==len({x["codec"] for x in block})==5 and all(x["total"]=="24" for x in block), "coverage")
        actual.append(sum(int(x["n"]) for x in block))
    print(tag, actual)
    check(actual==expected, "policy counts")
before, = [r for r in stats if (r["tag"],r["policy"],r["codec"])==("R020","fixed_near_cap","LIC-TCM")]
after, = [r for r in rows("extension",4) if r["scope"]=="near_rate_subset"]
check((before["n"],after["sources"])==("2","14"), "LIC-TCM")
print("LIC-TCM",before["n"],"->",after["sources"])
