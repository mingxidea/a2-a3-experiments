"""Summarize fixed configurations and pair A3 with real packets at similar actual rates."""
import argparse
import csv
import hashlib
from collections import defaultdict
from functools import lru_cache
import math
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
BUDGETS=(.005,.0075,.010,.015,.020,.035,.055,.080,.120,.160,.220)
METRICS=("psnr_db","ssim","ms_ssim","dino_mix","lpips","topiq_nr","liqe","dists")
SRC=[f"kodim{i:02}" for i in range(1,25)]
DRAWS=np.random.default_rng(121003).integers(24,size=(4000,24))


def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def write(p,rows):
    with (OUT/p).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


@lru_cache(maxsize=None)
def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def series(rows):
    out=[]
    for (codec,setting),ss in rows.items():
        assert sorted(r["source"] for r in ss)==SRC,(codec,setting,len(ss))
        ss=sorted(ss,key=lambda r:r["source"])
        bpp=np.array([r["bpp"] for r in ss])
        h=[float(r["header_bytes"])/float(r["stream_bytes"]) for r in ss if r.get("header_bytes") not in (None,"")]
        line=dict(codec=codec,setting=setting,n=24,mean_bpp=bpp.mean(),min_bpp=bpp.min(),
                  max_bpp=max(r.get("max_bpp",r["bpp"]) for r in ss),
                  mean_header_fraction=np.mean(h) if len(h)==24 else "")
        for name,cap in (("sources_at_015",.015),("sources_at_020",.020)):
            line[name]=sum(r.get("max_bpp",r["bpp"])<=cap for r in ss)
        for m in METRICS:
            if all(r.get(m) not in (None,"") for r in ss):
                x=np.array([float(r[m]) for r in ss])
                assert np.isfinite(x).all()
                line[m]=x.mean()
                line[m+"_lo"],line[m+"_hi"]=np.quantile(x[DRAWS].mean(axis=1),[.025,.975])
        out.append(line)
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifests",type=Path,nargs="+")
    ap.add_argument("--historical",type=Path,default=OUT/"historical-settings.csv")
    args=ap.parse_args()
    groups=defaultdict(list)
    a3_file=ROOT/"results/A7/metrics-and-complexity/kodak24_12rate_complete_all_metrics.csv"
    a3=defaultdict(list)
    for r in read(a3_file):
        a3[r["source"],r["tag"]].append(r)
    assert len(a3)==24*12
    reference={}
    for (source,tag),ss in a3.items():
        assert len(ss)==len({r["style"] for r in ss})==10 and len({r["reference_sha256"] for r in ss})==1
        reference[source]=ss[0]["reference_sha256"]
        for name,rate in [("A3-installed","installed_bpp"),("A3-first-use","first_use_bpp")]:
            rates=[float(r[rate]) for r in ss]
            row=dict(source=source,bpp=np.mean(rates),max_bpp=max(rates))
            for m in METRICS:
                col={"lpips":"lpips_cpu","topiq_nr":"official_topiq_nr_cpu","liqe":"liqe_cpu"}.get(m,m)
                row[m]=np.mean([float(r[col]) for r in ss])
            groups[name,tag].append(row)
    provenance=[dict(file=a3_file.relative_to(ROOT).as_posix(),sha256=digest(a3_file))]
    for path in args.manifests:
        for r in read(path):
            if r["codec"]=="LIC-TCM-resampled":
                r["codec"]="LIC-TCM"
            assert r["reference_sha256"]==reference[r["source"]]
            n=int(r["stream_bytes"])
            for key in ("reference","image","stream"):
                assert digest(ROOT/r[key])==r[key+"_sha256"],(r["source"],r["setting"],key)
            assert (ROOT/r["stream"]).stat().st_size==n and int(r["width"])*int(r["height"])==393216
            r["bpp"]=float(r["bpp"])
            assert abs(n*8/393216-r["bpp"])<1e-8
            if not r.get("header_bytes"):
                r["header_bytes"]=r.get("container_overhead") or r.get("container_bytes")
            groups[r["codec"],r["setting"]].append(r)
        provenance.append(dict(file=path.resolve().relative_to(ROOT).as_posix(),sha256=digest(path)))
    settings=series(groups)
    old=defaultdict(dict)
    for r in read(args.historical):
        if r["codec_family"]=="A3" or int(r["coverage_sources"])!=24:
            continue
        name=r["codec_family"]
        setting=r["setting"]
        key=(name,setting)
        m={"lpips_cpu":"lpips","official_topiq_nr_cpu":"topiq_nr","liqe_cpu":"liqe"}.get(r["metric"],r["metric"])
        line=old[key]
        line.update(codec=name,setting=setting,n=24,mean_bpp=float(r["mean_bpp"]),max_bpp=float(r["max_bpp"]))
        line[m]=float(r["mean"])
    settings+=list(old.values())
    provenance.append(dict(file=args.historical.resolve().relative_to(ROOT).as_posix(),sha256=digest(args.historical)))
    write("fixed-settings.csv",settings)
    budget_table=[]
    for cap in BUDGETS:
        for codec in sorted({r["codec"] for r in settings}):
            configs=[r for r in settings if r["codec"]==codec and r["max_bpp"]<=cap]
            scored=[r for r in configs if "dino_mix" in r]
            best=max(scored,key=lambda r:(r["dino_mix"],-r["mean_bpp"])) if scored else {}
            budget_table.append(dict(budget=cap,codec=codec,eligible_settings=len(configs),
                                     scored_settings=len(scored),**{k:v for k,v in best.items() if k!="codec"}))
    write("strict-budget.csv",budget_table)
    paired=[]
    for cap in BUDGETS:
        winners={r["codec"]:r["setting"] for r in budget_table if r["budget"]==cap and r.get("setting")}
        if "A3-installed" not in winners:
            continue
        baseline=sorted(groups["A3-installed",winners["A3-installed"]],key=lambda r:r["source"])
        for codec,setting in winners.items():
            if codec.startswith("A3-") or (codec,setting) not in groups:
                continue
            sample=sorted(groups[codec,setting],key=lambda r:r["source"])
            assert [r["source"] for r in sample]==[r["source"] for r in baseline]
            result=dict(budget=cap,codec=codec,setting=setting,a3_setting=winners["A3-installed"],sources=len(sample))
            for m in ("bpp",*METRICS):
                if all(r.get(m) not in (None,"") for r in sample):
                    delta=np.array([float(r[m])-float(a[m]) for r,a in zip(sample,baseline)])
                    result[m]=delta.mean()
                    result[m+"_lo"],result[m+"_hi"]=np.quantile(delta[DRAWS].mean(axis=1),[.025,.975])
            paired.append(result)
    write("strict-budget-paired.csv",paired)
    near=[]
    for (codec,tag),sources in groups.items():
        if codec!="A3-installed":
            continue
        for target in sorted({k[0] for k in groups if not k[0].startswith("A3-")}):
            candidates=defaultdict(list)
            for (model,setting),ss in groups.items():
                if model==target:
                    for r in ss:
                        candidates[r["source"]].append((r,setting))
            for a in sources:
                r,setting=min(candidates[a["source"]],key=lambda pair:(abs(math.log(pair[0]["bpp"]/a["bpp"])),pair[1]))
                ratio=max(a["bpp"],r["bpp"])/min(a["bpp"],r["bpp"])
                row=dict(tag=tag,source=a["source"],codec=target,nearest_setting=setting,
                         a3_bpp=a["bpp"],codec_bpp=r["bpp"],ratio=ratio,within_5pct=int(ratio<=1.05))
                for m in METRICS:
                    if r.get(m) not in (None,""):
                        row["codec_minus_a3_"+m]=float(r[m])-a[m]
                near.append(row)
    write("near-rate-pairs.csv",near)
    counts=[]
    for tag,codec in sorted({(r["tag"],r["codec"]) for r in near}):
        selected=[r for r in near if r["tag"]==tag and r["codec"]==codec and r["within_5pct"]]
        row=dict(tag=tag,codec=codec,matched=len(selected),total=24)
        for m in METRICS:
            col="codec_minus_a3_"+m
            if selected and all(col in r for r in selected):
                values=np.array([r[col] for r in selected])
                row[col]=values.mean()
                if len(values)>1:
                    draws=np.random.default_rng(121003).integers(len(values),size=(4000,len(values)))
                    row[col+"_lo"],row[col+"_hi"]=np.quantile(values[draws].mean(axis=1),[.025,.975])
        counts.append(row)
    write("near-rate-coverage.csv",counts)
    write("comparison-inputs.csv",provenance)


if __name__=="__main__":
    main()
