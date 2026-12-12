"""Exploratory source deletion on the public six-source scores and centre similarities."""
import csv
import math
from itertools import product
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "six"
SOURCES = ("kodim11","kodim20","kodim15","kodim12","kodim21","kodim22")
STYLES = ("Oil_Painting","Vector","Origami","Rick_Morty")
HIGH = ("R120","R160","R220")
ARMS = ("S0","Early","E3")


def require(test, reason):
    if not test:
        raise ValueError(reason)


def load(name):
    rows = {}
    with (DATA/name).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["tag"] not in HIGH:
                continue
            key = tuple(row[k] for k in ("source","style","tag","arm"))
            require(key not in rows, ("duplicate",key))
            rows[key] = row
    require(rows.keys()==set(product(SOURCES,STYLES,HIGH,ARMS)),name)
    return rows


def observations():
    scores, centres = load("scores.csv"), load("centres.csv")
    out = {}
    for key in product(SOURCES,STYLES,HIGH):
        hits, psnr = {}, {}
        for arm in ARMS:
            s, c = scores[key+(arm,)], centres[key+(arm,)]
            sim = {k[4:]:float(v) for k,v in c.items() if k.startswith("sim_")}
            require(len(sim)==22 and all(math.isfinite(x) for x in sim.values()), key)
            target = sim[key[1]]
            rank = 1+sum(v>target for v in sim.values())
            hits[arm] = int(rank==1)
            psnr[arm] = float(s["psnr_db"])
            require(target==float(c["target"]) and rank==int(c["rank"]) and
                    hits[arm]==float(s["csd_top1"]) and math.isfinite(psnr[arm]),key)
            for field in ("installed_bytes","first_use_bytes","installed_bpp","first_use_bpp"):
                require(s[field]==scores[key+("S0",)][field],(key,field))
        out[key] = hits["S0"],hits["E3"],psnr["E3"]-psnr["Early"]
    return out


def summarize(data, sources, tags):
    rows = [data[k] for k in product(sources,STYLES,tags)]
    n = len(rows)
    a,b,d = zip(*rows)
    gained = sum(i<j for i,j in zip(a,b))
    lost = sum(i>j for i,j in zip(a,b))
    net = gained-lost
    require(net==sum(b)-sum(a), "net changes")
    return dict(n=n,s0_hits=sum(a),e3_hits=sum(b),lost=lost,gained=gained,net=net,
                delta_pp=100*net/n,one_hit_pp=100/n,psnr_e3_minus_early_db=mean(d))


def analyze(data):
    out = []
    for scope,tags in [("R160",("R160",)),("high",HIGH),("R120",("R120",)),("R220",("R220",))]:
        full = summarize(data,SOURCES,tags)
        for source in SOURCES:
            own = summarize(data,[source],tags)
            rest = summarize(data,[s for s in SOURCES if s!=source],tags)
            for field in ("n","s0_hits","e3_hits","lost","gained","net"):
                require(own[field]+rest[field]==full[field],(scope,source,field))
            m = "psnr_e3_minus_early_db"
            require(math.isclose((own[m]+5*rest[m])/6,full[m],abs_tol=1e-12),scope)
            row = dict(scope=scope,source=source)
            for prefix,block in (("full",full),("source",own),("without",rest)):
                row.update({prefix+"_"+k:v for k,v in block.items()})
            row["shift_pp"] = rest["delta_pp"]-full["delta_pp"]
            # Only individual rates have a CSD guard. Never apply it to a pooled panel.
            row["without_below_csd_floor"] = "" if scope=="high" else int(100*rest["net"] < -3*rest["n"])
            out.append(row)
    return out


if __name__=="__main__":
    rows = analyze(observations())
    with (HERE/"sensitivity.csv").open("w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r["scope"],r["source"],f"{r['source_net']:+d}/{r['source_n']}",
              f"{r['without_net']:+d}/{r['without_n']} ({r['without_delta_pp']:+.2f} pp)",
              f"{r['without_psnr_e3_minus_early_db']:+.4f} dB")
