"""Generate the offline rankings from the two public six-source tables."""
from itertools import product
from pathlib import Path
import csv
import json
import math
import re

HERE = Path(__file__).resolve().parent
SIX = HERE.parent / "six"
SOURCES = ("kodim11","kodim20","kodim15","kodim12","kodim21","kodim22")
STYLES = ("Oil_Painting","Vector","Origami","Rick_Morty")
TAGS = ("R120","R160","R220")
ARMS = ("S0","Early","E3")
METRICS = ("psnr_db","dino_mix","lpips_cpu","nr_r03_target_style_score")


def check(value, what):
    if not value:
        raise ValueError(what)


def load(name,tags):
    rows = {}
    with (SIX/name).open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            k = tuple(r[x] for x in ("source","style","tag","arm"))
            check(k not in rows,k)
            rows[k] = r
    check(rows.keys()==set(product(SOURCES,STYLES,tags,ARMS)),name)
    return rows


def build():
    scores = load("scores.csv",("R015","R055",*TAGS))
    centres = load("centres.csv",TAGS)
    cells = []
    for s,y,t in product(SOURCES,STYLES,TAGS):
        arms = {}
        for a in ARMS:
            k = s,y,t,a
            row = centres[k]
            sim = {f[4:]:float(v) for f,v in row.items() if f.startswith("sim_")}
            check(len(sim)==22 and all(-1<=v<=1 and re.fullmatch(r"[A-Za-z0-9_]+",f)
                                       for f,v in sim.items()),k)
            order = sorted(sim,key=sim.get,reverse=True)
            rival = next(label for label in order if label!=y)
            rank = order.index(y)+1
            margin = sim[y]-sim[rival]
            check(sim[y]==float(row["target"]) and order[0]==row["winner"] and rival==row["rival"]
                  and rank==int(row["rank"]) and abs(margin-float(row["margin"]))<1e-12,k)
            check((rank==1)==float(scores[k]["csd_top1"]),k)
            metrics = [float(scores[k][f]) for f in METRICS]
            check(all(math.isfinite(x) for x in metrics),k)
            arms[a] = dict(rank=rank,margin=margin,target=sim[y],rival=rival,peak=sim[rival],
                           order=[[label,sim[label]] for label in order], metrics=metrics)
        diff = int(arms["E3"]["rank"]==1)-int(arms["S0"]["rank"]==1)
        cells.append(dict(source=s,style=y,tag=t,arms=arms,diff=diff))
    losses = [r for r in cells if r["diff"]<0]
    focus = [r for r in losses if r["arms"]["E3"]["rival"]=="American_Cartoon"]
    check(len(losses)==7 and sum(c["diff"]>0 for c in cells)==8,"frozen changes")
    check({(r["source"],r["style"],r["tag"]) for r in focus}==
          set(product(["kodim15"],["Vector","Rick_Morty"],TAGS)),"headline")
    return cells


if __name__=="__main__":
    cells = build()
    data = json.dumps(cells,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    (HERE/"panel.js").write_text("window.CENTRES="+data+";\n",encoding="utf-8")
    print("72 cases / 216 rankings / 4752 scores / 7 losses, 8 gains")
