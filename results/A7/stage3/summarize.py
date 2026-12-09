"""Summarize source-matched Kodak panels and compare with measured budget frontiers."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"stage0"),str(HERE.parent/"evaluation")]
from baseline import KEY, SOURCES, STYLES, TAGS, validate_grid
from pilot import LIMITS, atomic, number, read, sha

METRICS=("dino_mix","dino_cls","dino_patch4x4_mean","dino_patch_p20","lpips_cpu","clip_i_cpu",
         "psnr_db","ssim","ms_ssim","ms_ssim_rgb","dists","csd_cpu","nr_r03_selectivity",*LIMITS)
FIELDS=("installed_bpp","first_use_bpp",*METRICS)
PAIRS=list(combinations(range(len(TAGS)),2))


def index(rows):
    validate_grid(rows,TAGS)
    return {tuple(r[k] for k in KEY):r for r in rows}


def cubes(by_key):
    result={k:np.asarray([[[number(by_key[s,y,t],k) for t in TAGS] for y in STYLES] for s in SOURCES])
            for k in FIELDS}
    if np.any(np.diff(result["installed_bpp"],axis=2)<=0):
        raise ValueError("Non-increasing measured rate within a matched trajectory")
    return result


class Bootstrap:
    def __init__(self):
        self.draws=np.random.default_rng(20261208).integers(len(SOURCES),size=(10000,len(SOURCES)))

    def stats(self,values):
        """One equal-weight average per source before resampling."""
        per_source=np.asarray(values).reshape(len(SOURCES),-1).mean(axis=1)
        lo,hi=np.percentile(per_source[self.draws].mean(axis=1),[2.5,97.5])
        return dict(mean=float(per_source.mean()),ci95=[float(lo),float(hi)])

    def ratio(self,n,d):
        n,d=n.reshape(len(SOURCES),-1).sum(1),d.reshape(len(SOURCES),-1).sum(1)
        den=d[self.draws].sum(1)
        valid=den>0
        interval=np.percentile(n[self.draws].sum(1)[valid]/den[valid],[2.5,97.5]).tolist() if valid.any() else None
        return dict(mean=float(n.sum()/d.sum()) if d.sum() else None, numerator=int(n.sum()),
                    denominator=int(d.sum()),ci95=interval,valid_draws=int(valid.sum()))


def conflict(c,boot,pairs):
    lo,hi=zip(*pairs)
    improve=c["dino_mix"][:,:,hi]>c["dino_mix"][:,:,lo]
    fall=c["nr_r03_target_style_score"][:,:,hi]<c["nr_r03_target_style_score"][:,:,lo]
    return boot.ratio(improve&fall,improve)


def compare(base,new):
    boot=Bootstrap()
    summaries=[]
    panels={"archive":base,"A7":new}
    guard={k:{"delta":boot.stats(new[k]-base[k]),"drop_limit":v,
              "passed":bool((new[k]-base[k]).mean() >= -v)} for k,v in LIMITS.items()}
    report=dict(bootstrap_draws=10000,seed=20261208,cluster="source",sources=24,styles=10,
                guardrails=guard,paired={},conflict={},spearman={},monotonicity_by_style=[])
    for name,c in panels.items():
        report["conflict"][name]=conflict(c,boot,PAIRS)
        for j,t in enumerate(TAGS):
            r=dict(receiver=name,tag=t,sources=24,styles=10,installed_bpp_max=float(c["installed_bpp"][:,:,j].max()))
            for k in FIELDS:
                st=boot.stats(c[k][:,:,j])
                r.update({k:st["mean"],k+"_lo":st["ci95"][0],k+"_hi":st["ci95"][1]})
            pool=[(i,j) for i in range(j)]
            rate=conflict(c,boot,pool) if pool else {}
            r["style_conflict_given_dino_gain"]=rate.get("mean")
            r["conflict_count"]=rate.get("numerator",0)
            r["dino_gain_pairs"]=rate.get("denominator",0)
            summaries.append(r)
    for field in ("psnr_db","ssim","ms_ssim","ms_ssim_rgb","dists","lpips_cpu","dino_mix","clip_i_cpu"):
        sign=-1 if field in ("dists","lpips_cpu") else 1
        out={}
        for lo,hi in PAIRS:
            d={n:c[field][:,:,hi]-c[field][:,:,lo] for n,c in panels.items()}
            out[f"{TAGS[lo]}_to_{TAGS[hi]}"]={n:{"delta":boot.stats(x),"win_rate":boot.stats(sign*x>0)}
                                                for n,x in d.items()}
            out[f"{TAGS[lo]}_to_{TAGS[hi]}"]["added_improvement"]=boot.stats(sign*(d["A7"]-d["archive"]))
        report["paired"][field]=out
        for name,c in panels.items():
            rho={}
            for j,style in enumerate(STYLES):
                arr=c[field][:,j,:]
                ranks=rankdata(arr,axis=1)
                for i,s in enumerate(SOURCES):
                    v=ranks[i]
                    rho[f"{s}/{style}"]=float(np.corrcoef(v,rankdata(c["installed_bpp"][i,j]))[0,1]) if np.ptp(v)>0 else None
                delta=arr[:,-1]-arr[:,TAGS.index("R015")]
                report["monotonicity_by_style"].append(dict(receiver=name,metric=field,style=style,
                    R015_to_R220=boot.stats(delta),adjacent_win_rate=boot.stats(sign*np.diff(arr,axis=1)>0)))
            report["spearman"].setdefault(field,{})[name]=rho
    return summaries,report


def budgets(table,summary):
    """Same complete-setting selection as A6 budget_frontier_rows (DINO, then rate, then name)."""
    value_fields={"dino_mix":"dino_mix_mean","lpips_cpu":"lpips_mean",
                  "official_topiq_nr_cpu":"official_topiq_nr_mean","liqe_cpu":"liqe_mean"}
    results=[]
    for budget in sorted({number(r,"budget") for r in table}):
        for label in ("archive","A7"):
            candidates=[r for r in summary if r["receiver"]==label and r["installed_bpp_max"]<=budget+1e-15]
            if candidates:
                best=min(candidates,key=lambda r:(-r["dino_mix"],r["installed_bpp"],r["tag"]))
                results.append(dict(budget=budget,codec=label,setting=best["tag"],actual_bpp_mean=best["installed_bpp"],
                                    actual_bpp_max=best["installed_bpp_max"],**{k:best[k] for k in value_fields}))
        for r in table:
            if number(r,"budget")!=budget or r["codec"]=="A3" or int(r["coverage_sources"])!=24:
                continue
            if r["selected_by"]!="dino_mix" or number(r,"actual_bpp_max")>budget+1e-15:
                raise ValueError(f"Ineligible conventional comparison: {r}")
            results.append(dict(budget=budget,codec=r["codec"],setting=r["setting"],actual_bpp_mean=number(r,"actual_bpp_mean"),
                                actual_bpp_max=number(r,"actual_bpp_max"),**{k:number(r,col) for k,col in value_fields.items()}))
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=Path("/root/a7"))
    args=p.parse_args()
    work=args.work.resolve()
    root=work/"stage3_kodak24"
    points=root/"a7_kodak24_points.csv"
    receipt=json.loads((root/"scoring_receipt.json").read_bytes())
    if receipt["points_sha256"]!=sha(points) or receipt["manifest_sha256"]!=sha(root/"manifest.csv"):
        raise ValueError("Score receipt mismatch")
    raw=root/"a7_kodak24_monotonicity_audit.json"
    oldpath=work/"stage0/baseline_12rate_fr_full.csv"
    frozen=work/"archive_frozen.csv"
    archive=index(read(oldpath))
    orig=index(read(frozen))
    new=index(read(points))
    for k,r in archive.items():
        if r["reference_sha256"]!=new[k]["reference_sha256"]:
            raise ValueError(f"Unmatched source: {k}")
        if any(abs(number(orig[k],col)-number(r,col))>1e-12 for col in ("installed_bpp","first_use_bpp")):
            raise ValueError(f"Historical rate mismatch: {k}")
        rank=int(number(orig[k],"target_rank_cpu"))
        hit=int(rank==1)
        if not 1<=rank<=22 or orig[k].get("csd_top1") and number(orig[k],"csd_top1")!=hit:
            raise ValueError(f"Invalid historical CSD rank: {k}")
        s,y,t=k
        own=number(orig[k],"nr_r03_target_style_score")
        others=[number(orig[s,other,t],"nr_r03_prediction_"+y) for other in STYLES if other!=y]
        selectivity=sum((own>v)+.5*(own==v) for v in others)/len(others)
        if orig[k].get("nr_r03_selectivity") and abs(number(orig[k],"nr_r03_selectivity")-selectivity)>1e-9:
            raise ValueError(f"Inconsistent historical selectivity: {k}")
        archive[k]={**orig[k],**r,"csd_top1":hit,"nr_r03_selectivity":selectivity}
    summary,report=compare(cubes(archive),cubes(new))
    report["input_sha256"]={p.name:sha(p) for p in (points,frozen,oldpath,work/"inputs/benchmark_005_to_220_frontiers.csv")}
    atomic(root/"a7_kodak24_summary_by_point.csv",summary)
    atomic(raw,report)
    budget=budgets(read(work/"inputs/benchmark_005_to_220_frontiers.csv"),summary)
    atomic(root/"a7_codec_budgets.csv",budget)
    from figures import figures,montage
    figures(summary,report,budget,root)
    montage(archive,new,root)


if __name__=="__main__":
    main()
