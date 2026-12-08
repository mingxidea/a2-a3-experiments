"""Summarize only the archived Omni development split, using frozen A4 DINO scores."""
import argparse
import csv
import hashlib
from pathlib import Path
import numpy as np

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive",type=Path)
    p=ap.parse_args().archive
    archive=p/"dev_teacher.npz"
    features=np.load(archive,allow_pickle=False)
    with (p/"dev_teacher_comparison.csv").open(encoding="utf-8-sig",newline="") as f:
        variant={r["id"]:int(r["degradation_variant"]) for r in csv.DictReader(f) if r["tier"]=="degraded"}
    cases={}
    for ident,tier,value in zip(features["id"],features["tier"],features["dino_mix"],strict=True):
        cases.setdefault(str(ident),{})[str(tier)] = float(value)
    assert len(cases)==429 and set(cases)==set(variant)
    groups={}
    for i,s in cases.items():
        assert set(s)=={"matched","mismatched","crop80","degraded"}
        method=(int(hashlib.sha256(i.encode()).hexdigest()[:8],16)+variant[i])%3
        for c in ("degraded","crop80","mismatched"):
            groups.setdefault(c,[]).append((s["matched"],s[c]))
        label=("down_up","corner_crop","mirror_affine")[method]
        groups.setdefault("degraded_"+label,[]).append((s["matched"],s["degraded"]))
    rows=[]
    for c,v in groups.items():
        intact,other=np.array(v).T
        d=intact-other
        r=dict(condition=c,n=len(v),wins=int((d>0).sum()),ties=int((d==0).sum()),strict_win_rate=float((d>0).mean()))
        for name,vals in (("condition_score",other),("matched_minus_condition",d)):
            for q in (5,25,50,75,95):
                r[f"{name}_p{q}"]=float(np.percentile(vals,q))
        rows.append(r)
    dest=Path(__file__).with_name("omni_dev_content_axis.csv")
    with dest.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print([(r["condition"],r["wins"],r["n"],r["strict_win_rate"]) for r in rows])
if __name__=="__main__":
    main()

