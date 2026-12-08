"""Describe the two crop failures across archived sources, styles and rates."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean,median

def run(folder):
    with (folder/"kodak24_dino_conditions.csv").open(encoding="utf-8-sig",newline="") as f:
        grouped=defaultdict(dict)
        for r in csv.DictReader(f):
            grouped[r["id"]][r["condition"]]=r
    g=defaultdict(list)
    for rows in grouped.values():
        intact=rows["intact"]
        for crop in ("crop80","crop50"):
            for key in ("tag","style","source"):
                d=float(intact["dino_mix"])-float(rows[crop]["dino_mix"])
                g[crop,key,intact[key]].append(d)
    with (folder/"crop_sensitivity_by_group.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f)
        w.writerow(("condition","group_by","value","pairs","strict_win_rate","mean_intact_minus_crop","median_intact_minus_crop"))
        for (c,k,v),ds in sorted(g.items()):
            w.writerow((c,k,v,len(ds),mean(d>0 for d in ds),mean(ds),median(ds)))
    for c in ("crop80","crop50"):
        for k in ("source","tag","style"):
            values=[(mean(d>0 for d in ds),v) for (cc,kk,v),ds in g.items() if (cc,kk)==(c,k)]
            print(c,k,min(values),max(values))
if __name__=="__main__":
    run(Path(__file__).resolve().parent)

