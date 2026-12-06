"""Plot the locked eight-rate crop controls and content-ordering agreement across all rate pairs."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


TAGS = ("R015","R020","R035","R055","R080","R120","R160","R220")
LABELS = [f"{int(t[1:])/1000:.3f}" for t in TAGS]


def source(run, name, expected):
    data = (run / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Frozen report input has changed: {name}")
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))


def plot(run):
    report = json.loads((run/"kodak_report.json").read_bytes())
    sums = report["source_sha256"]
    control = source(run,"crop_rate_eval.csv",sums["crop_rate_eval"])
    crop = {r["tag"]:r for r in control if r["score_axis"] == "fr_r03_joint" and r["tag"] in TAGS}
    pairs = source(run,"kodak_rate_pairs.csv",sums["per_pair"])
    if len(pairs) != 6720 or set(crop) != set(TAGS):
        raise ValueError("Incomplete Kodak rate grid")
    draws = np.zeros((8,8), dtype=int)
    correct = np.zeros_like(draws)
    for r in pairs:
        lo,hi = TAGS.index(r["lo_tag"]), TAGS.index(r["hi_tag"])
        direction = np.sign(float(r["archived_dino_cls_higher_minus_lower"]))
        if direction:
            draws[lo,hi] += 1
            correct[lo,hi] += direction == np.sign(float(r["fr_r03_content_higher_minus_lower"]))
    recorded = report["rate_comparisons"]["archived_dino_cls"]["metrics"]["fr_r03_content"]
    if (draws.sum() != 6720 or np.any(draws[np.triu_indices(8,k=1)] != 240)
            or abs(correct.sum()/draws.sum()-recorded["estimate"]) > 1e-10):
        raise ValueError("Rate-pair agreement does not match the formal evaluation")

    fig, (a,b) = plt.subplots(1,2,figsize=(12.3,5.3),gridspec_kw={"width_ratios":(1.25,1)})
    x = np.arange(8)
    for key,label,color,marker in (("intact_gt_crop80","80% crop","#007081","o"),
                                    ("intact_gt_crop50","50% crop","#995317","s")):
        val,low,high = [np.array([float(crop[t][key+suffix]) for t in TAGS])*100
                        for suffix in ("_rate","_ci95_lo","_ci95_hi")]
        a.plot(x,val,color=color,label=label,marker=marker,linewidth=2,markersize=5)
        a.fill_between(x,low,high,color=color,alpha=.12,linewidth=0)
    a.set_title("FR ranking of intact and cropped images",loc="left",fontweight="bold")
    a.set_xlabel("Nominal rate (bits per pixel)")
    a.set_ylabel("Win rate of the target FR joint score")
    a.set_ylim(-1,101)
    a.set_xticks(x,LABELS,rotation=35,ha="right")
    a.yaxis.set_major_formatter(PercentFormatter())
    a.grid(axis="y",alpha=.2)
    a.legend(loc="lower right",frameon=False)

    values = np.divide(correct*100,draws,out=np.full((8,8),np.nan),where=draws!=0)
    cmap=plt.get_cmap("viridis").copy()
    cmap.set_bad("#f5f5f5")
    image=b.imshow(values,vmin=0,vmax=100,cmap=cmap)
    for i,j in zip(*np.where(draws)):
        b.text(j,i,f"{values[i,j]:.0f}",ha="center",va="center",fontsize=8,
               color="black" if values[i,j]>=62 else "white")
    b.set_xticks(x,LABELS,rotation=35,ha="right")
    b.set_yticks(x,LABELS)
    b.set_xlabel("Higher nominal rate (bpp)")
    b.set_ylabel("Lower nominal rate (bpp)")
    b.set_title("FR content agreement with DINOv2",loc="left",fontweight="bold")
    fig.colorbar(image,ax=b,fraction=.042,pad=.035,format=PercentFormatter())
    for ax in (a,b):
        for side in ("top","right"):
            ax.spines[side].set_visible(False)
    fig.suptitle("Kodak24  |  Frozen Style-TOPIQ R03",x=.07,ha="left",fontsize=17,fontweight="bold")
    fig.text(.075,.025,"24 sources × 10 target styles per rate. Shading shows 95% source-bootstrap intervals. "
             "Each heatmap cell compares 240 same-source, same-style pairs.",fontsize=9,color="#38444d")
    fig.subplots_adjust(left=.08,right=.965,top=.84,bottom=.22,wspace=.34)
    out=run/"kodak24_eight_rate_validation.png"
    fig.savefig(out,dpi=180,facecolor="white",bbox_inches="tight",pad_inches=.2)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    plot(p.parse_args().run)
