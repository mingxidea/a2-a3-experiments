"""Build eight-rate A3 tables and strict common-setting Kodak24 codec frontiers."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
STYLES = ("Vector","Pop_Art","LEGO","Line","Poly","Origami","Oil_Painting","3D_Chibi","Rick_Morty","Ghibli")
SOURCES = tuple(f"kodim{i:02}" for i in range(1,25))
BUDGETS = (.015,.020,.035,.055,.080,.120,.160,.220)
SEED = 20261208
DRAWS = np.random.default_rng(SEED).integers(0,24,(10000,24))
CODECS = ("A3R3 New10","vtm_yuv444","mbt2018","cheng2020-anchor")
METRICS = ("dino_mix","dino_cls","lpips_cpu","official_topiq_nr_cpu","liqe_cpu")
MAIN = ("installed_bpp","first_use_bpp","dino_cls","dino_patch4x4_mean","dino_patch_p20","dino_mix","lpips_cpu",
        "official_topiq_nr_cpu","liqe_cpu","clip_i_cpu","csd_cpu","csd_top1","csd_mean_rank",
        "nr_r03_target_style_score","nr_r03_selectivity")

def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def save(name, rows):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)

def group(rows,*keys):
    result=defaultdict(list)
    for r in rows:
        result[tuple(r[k] for k in keys)].append(r)
    return result

def stats(x):
    x=np.asarray(x,dtype=float)
    assert x.shape==(24,) and np.isfinite(x).all()
    ci=np.quantile(x[DRAWS].mean(axis=1),[.025,.975])
    return dict(mean=x.mean(),std=x.std(ddof=1),ci95_low=ci[0],ci95_high=ci[1])

def main_table(rows):
    assert len(rows)==1920 and len({r["id"] for r in rows})==1920
    data=group(rows,"tag","source")
    table=[]
    a3=[]
    for budget in BUDGETS:
        tag=f"R{round(budget*1000):03}"
        means=[]
        for source in SOURCES:
            cell=data[(tag,source)]
            assert len(cell)==10 and {r["style"] for r in cell}==set(STYLES)
            for r in cell:
                assert float(r["target_bpp"])==budget
                for prefix in ("installed","first_use"):
                    v=int(r[prefix+"_bytes"])*8/393216
                    assert abs(float(r[prefix+"_bpp"])-v)<1e-13
                assert float(r["first_use_bpp"])>=float(r["installed_bpp"])
                rank=int(r["target_rank_cpu"]); assert 1<=rank<=22
                r["csd_top1"]=float(rank==1)
                r["csd_mean_rank"]=rank
                own=float(r["nr_r03_target_style_score"])
                col="nr_r03_prediction_"+r["style"]
                assert abs(own-float(r[col]))<1e-12
                others=[float(q[col]) for q in cell if q["style"]!=r["style"]]
                r["nr_r03_selectivity"]=np.mean([(own>s)+.5*(own==s) for s in others])
            vals={k:np.mean([float(r[k]) for r in cell]) for k in MAIN}
            means.append(vals)
            a3.append(dict(**vals,base_codec=CODECS[0],source=source,setting=tag,variant="A3",
                        bpp=vals["installed_bpp"],max_bpp=max(float(r["installed_bpp"]) for r in cell)))
        row=dict(tag=tag,budget=budget,sources=24,styles=10,images=240)
        for met in MAIN:
            row.update({met+"_"+k:v for k,v in stats([m[met] for m in means]).items()})
        table.append(row)
    save("table1_kodak24_8rate_main.csv",table)
    return table,a3

def merge_dino(rows,drows):
    idx={(r["source"],r["codec"],r["setting"]):r for r in drows}
    assert len(idx)==len(drows)==len(rows)
    for row in rows:
        k=tuple(row[x] for x in ("source","codec","setting"))
        d=idx.pop(k)
        assert all(row[f]==d[f] for f in ("sha256","reference_sha256")) and float(row["bpp"])==float(d["bpp"])
        for f in ("dino_cls","dino_mix","dino_patch4x4_mean","dino_patch_p20"):
            row[f]=float(d[f]); assert np.isfinite(row[f])
        for src,dest in (("lpips","lpips_cpu"),("topiq_nr","official_topiq_nr_cpu"),("liqe","liqe_cpu")):
            row[dest]=float(row[src]); assert np.isfinite(row[dest])
        row["bpp"]=row["max_bpp"]=float(row["bpp"])
    assert not idx

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def audit(rows,repo,ext):
    seen={}
    for r in rows:
        for key,h in (("reference","reference_sha256"),("stream","bitstream_sha256"),("image","sha256")):
            path=(repo if key=="reference" or not ext else OUT)/r[key]
            if path not in seen:
                seen[path]=sha(path)
            assert seen[path]==r[h],path
            if key=="stream":
                assert path.stat().st_size==int(r["bitstream_bytes"]) and abs(path.stat().st_size*8/393216-float(r["bpp"]))<1e-13
    return len(seen)

def frontiers(table, a3, base, extra):
    allrows=a3+base+extra
    groups=group(allrows,"base_codec","setting")
    settings=[]
    for (codec,setting),rows in groups.items():
        assert len({r["source"] for r in rows})==len(rows)
        if {r["source"] for r in rows}!=set(SOURCES):
            continue
        order=sorted(rows,key=lambda r:r["source"])
        for met in METRICS:
            settings.append(dict(codec=codec,setting=setting,variant=rows[0]["variant"],metric=met,
                       mean_bpp=np.mean([r["bpp"] for r in rows]),max_bpp=max(r["max_bpp"] for r in rows),
                       **stats([r[met] for r in order])))
    for (_,met),cells in group(settings,"codec","metric").items():
        sign=-1 if met=="lpips_cpu" else 1
        for c in cells:
            def dominates(other, field):
                return (other[field]<=c[field] and sign*other["mean"]>=sign*c["mean"]
                    and (other[field]<c[field] or sign*other["mean"]>sign*c["mean"]))
            c["frontier_mean_bpp"]=int(not any(dominates(other,"mean_bpp") for other in cells))
            c["frontier_max_bpp"]=int(not any(dominates(other,"max_bpp") for other in cells))
    save("benchmark_kodak24_8rate_frontiers.csv",[dict(r,metric=r["metric"].removesuffix("_cpu")) for r in settings])
    slices=[]
    for b in BUDGETS:
        for codec in CODECS:
            for met in METRICS:
                cand=[q for q in settings if q["codec"]==codec and q["metric"]==met and q["max_bpp"]<=b]
                old=[r for r in (a3 if codec==CODECS[0] else base) if r["base_codec"]==codec and r["max_bpp"]<=b]
                now=[r for r in allrows if r["base_codec"]==codec and r["max_bpp"]<=b]
                def covered(rows):
                    return max((len({r["source"] for r in group_rows}) for group_rows in group(rows,"setting").values()),default=0)
                details=dict(budget=b,codec=codec,metric=met,historical_best_single_setting_coverage=covered(old),
                            historical_any_setting_sources=len({r["source"] for r in old}),best_single_setting_coverage=covered(now),
                            any_setting_sources=len({r["source"] for r in now}),eligible_settings=len(cand))
                if cand:
                    c=min(cand,key=lambda v:(v["mean"] if met=="lpips_cpu" else -v["mean"],v["mean_bpp"],v["setting"]))
                    details.update({k:c[k] for k in ("setting","variant","mean_bpp","max_bpp","mean","std","ci95_low","ci95_high")})
                slices.append(details)
    save("table2_budget_slices_8rate.csv",[dict(r,metric=r["metric"].removesuffix("_cpu")) for r in slices])
    return settings,slices

def render(table, settings):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":9,"axes.spines.right":False,"axes.spines.top":False,"pdf.fonttype":42})
    fig,axs=plt.subplots(2,2,figsize=(10.4,7.5),layout="constrained")
    colors=["#882e72","#117733","#337db2","#c47313"]
    labels=["A3R3 New10","VTM 4:4:4","MBT2018","Cheng2020 Anchor"]
    x=np.array([r["installed_bpp_mean"] for r in table])
    for ax,met,title in zip(axs.flat[:3],("dino_mix","lpips_cpu","official_topiq_nr_cpu"),
                            ("(a) Spatial content similarity","(b) Perceptual distance","(c) Technical image quality")):
        ax.set_title(title,loc="left",weight="bold")
        ax.plot(x,[r[met+"_mean"] for r in table],color=colors[0],marker="o",ms=4,label=labels[0],zorder=4)
        ax.fill_between(x,[r[met+"_ci95_low"] for r in table],[r[met+"_ci95_high"] for r in table],color=colors[0],alpha=.12)
        for i,codec in enumerate(CODECS[1:],1):
            eligible=[r for r in settings if r["codec"]==codec and r["metric"]==met and r["max_bpp"]<=.22]
            cells=[]
            for c in sorted(eligible,key=lambda r:(r["mean_bpp"],r["mean"] if met=="lpips_cpu" else -r["mean"])):
                if not cells or (c["mean"]<cells[-1]["mean"] if met=="lpips_cpu" else c["mean"]>cells[-1]["mean"]):
                    cells.append(c)
            ax.plot([v["mean_bpp"] for v in cells],[v["mean"] for v in cells],marker=("s","^","D")[i-1],
                   markersize=3.5,lw=1.4,color=colors[i],label=labels[i])
        ax.set_ylabel({"dino_mix":"DINOv2 spatial similarity (higher)","lpips_cpu":"LPIPS (lower)","official_topiq_nr_cpu":"TOPIQ-NR (higher)"}[met])
    axs[0,0].legend(frameon=False,fontsize=8)
    ax=axs[1,1]; twin=ax.twinx()
    ax.set_title("(d) Target style",loc="left",weight="bold")
    a=ax.plot(x,[r["nr_r03_target_style_score_mean"] for r in table],color=colors[0],marker="o",ms=4,label="NR R03")
    b=twin.plot(x,[100*r["csd_top1_mean"] for r in table],color="#165a78",ls="--",marker="x",label="CSD top-1")
    ax.set_ylabel("Target preference",color=colors[0]);twin.set_ylabel("CSD top-1 (%)",color="#165a78")
    for xv in (x[0],x[5]):
        ax.axvline(xv,ls=":",lw=1,color=".55",zorder=0)
    ax.legend(a+b,[v.get_label() for v in a+b],frameon=False,fontsize=8)
    for ax in axs.flat:
        ax.grid(axis="y",alpha=.22)
        ax.set_xscale("log")
        ax.set_xticks([.005,.015,.035,.08,.12,.22],[".005",".015",".035",".080",".120",".220"])
        ax.set_xlabel("Mean installed bits per original pixel")
    for ext in ("png","pdf"):
        fig.savefig(OUT/("fig1_dual_axis_pareto_8rate."+ext),dpi=300,bbox_inches="tight")
    plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--a4",type=Path,required=True)
    p.add_argument("--main-only",action="store_true")
    a=p.parse_args()
    table,a3=main_table(read(a.a4))
    if a.main_only:
        return
    old=a.repo/"results/A2-codec-demo/baselines-resampled-kodak24"
    base=read(old/"measurements_resampled_kodak24.csv")+read(old/"measurements_native_kodak24_under_024.csv")
    assert len(base)==809
    merge_dino(base,read(OUT/"baselines_kodak24_dino_spatial.csv"))
    extra=read(OUT/"extension_scored.csv")
    drows=[r for f in sorted(OUT.glob("extension*_dino.csv")) for r in read(f)]
    merge_dino(extra,drows)
    file_counts=[audit(base,a.repo,False),audit(extra,a.repo,True)]
    settings,slices=frontiers(table,a3,base,extra)
    render(table,settings)
    assert len(slices)==8*4*5 and all(r["best_single_setting_coverage"]==24 for r in slices)
    print("historical",len(base),"extension",len(extra),"verified file counts",file_counts,"slice rows",len(slices))
    print("R03 selectivity",np.mean([v["nr_r03_selectivity_mean"] for v in table]))
if __name__=="__main__":
    main()
