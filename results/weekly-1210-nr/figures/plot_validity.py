"""Plot separate evaluator comparisons from the frozen output tables."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
MODELS = [("r03", "R03 Style-TOPIQ-NR"), ("a3_style_nr", "A3 Style-TOPIQ-NR"), ("qwen","Qwen3-VL-2B (joint)"),
          ("official_nr", "Official TOPIQ-NR"), ("liqe", "LIQE"), ("tech", "Tech-TOPIQ-NR"),
          ("qualiclip", "QualiCLIP"), ("qrealign", "Q-ReAlign")]
BLUE, ORANGE = "#0072B2", "#D55E00"


def read(name):
    with (RESULTS/name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def point(ax, y, row, fields, color, marker="o"):
    value, lo, hi = (float(row[k]) for k in fields)
    ax.errorbar(value, y, xerr=[[value-lo],[hi-value]], color=color, marker=marker,
                markersize=5, elinewidth=1.2, capsize=2, zorder=3)


def setup(ax, names, title, limits, ticks):
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_ylim(len(names)-0.3, -0.7)
    ax.set_xlim(*limits)
    ax.set_xticks(ticks)
    ax.axvline(0, lw=0.9, color="#737373")
    ax.grid(axis="x",color="#e3e3e3",linewidth=0.65)
    ax.tick_params(axis="y",length=0)
    ax.set_title(title, fontweight="bold", loc="left", fontsize=11, pad=10)
    for side in ("top", "left", "right"):
        ax.spines[side].set_visible(False)


def main():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42,
                         "axes.axisbelow":True, "savefig.facecolor":"white"})
    figure, (omni,kodak,human) = plt.subplots(1,3,figsize=(13.2,3.8))
    figure.subplots_adjust(left=.127,right=.99,bottom=.26,top=.81,wspace=.77)
    overall = {r["model"]:r for r in read("omni/macro-correlations.csv") if r["metric"]=="SRCC"}
    within = {r["model"]:r for r in read("omni/within-author-category-spearman.csv") if r["persona"]=="macro"}
    qwen = next(r for r in read("omni/qwen-aligned-author-category-spearman.csv")
                if r["model"]=="qwen" and r["persona"]=="macro")
    assert int(qwen["n"])==333
    overall["qwen"] = dict(macro=qwen["pooled_srcc"],ci95_low=qwen["pooled_ci95_low"],ci95_high=qwen["pooled_ci95_high"])
    within["qwen"] = dict(srcc=qwen["within_author_category_srcc"],ci95_low=qwen["within_author_category_ci95_low"],
                          ci95_high=qwen["within_author_category_ci95_high"])
    setup(omni,[v for _,v in MODELS],"A   Omni simulated preference",(-.2,1.0),[0,.25,.5,.75,1])
    for i,(m,_) in enumerate(MODELS):
        point(omni,i-.16,overall[m],("macro","ci95_low","ci95_high"),BLUE)
        point(omni,i+.16,within[m],("srcc","ci95_low","ci95_high"),ORANGE,"s")
    omni.set_xlabel("Macro rank correlation")
    handles = [Line2D([],[],color=c,marker=s,linestyle="none",label=l)
               for c,s,l in [(BLUE,"o","All images"),(ORANGE,"s","Within author style")]]
    omni.legend(handles=handles,loc="upper center",bbox_to_anchor=(.47,-.28),ncol=2,
                fontsize=8,frameon=False,handletextpad=.2,columnspacing=.8)

    crows = read("kodak/within_style_rate.csv")
    setup(kodak,["R03 Style-TOPIQ-NR","Official TOPIQ-NR","LIQE","QualiCLIP","Q-ReAlign"],
          "B   Kodak style similarity (CSD)",(-.35,.35),[-.3,-.15,0,.15,.3])
    assert [r["model"] for r in crows]==["R03_target","Official_TOPIQ_NR","LIQE","QualiCLIP","Q-ReAlign"]
    for i,r in enumerate(crows):
        point(kodak,i,r,("within_style_rate_rho","low","high"),ORANGE,"s")
    kodak.set_xlabel("Rank correlation within style and rate")
    hrows = {r["model"]:r for r in read("human-tech/metrics.csv")}
    hmodels = [("official_topiq_nr","Official TOPIQ-NR"),("tech_topiq_nr","Tech-TOPIQ-NR"),
               ("liqe_frozen","LIQE"),("qualiclip_frozen","QualiCLIP"),("qrealign_frozen","Q-ReAlign")]
    coco = {r["model"]:r for r in read("human-tech/coco73_metrics.csv") if r["scope"]=="all"}
    setup(human,[v for _,v in hmodels],"C   Human technical quality",(-.35,.8),[-.25,0,.25,.5,.75])
    for i,(m,_) in enumerate(hmodels):
        point(human,i-.13,hrows[m],("srcc","source_low","source_high"),BLUE)
        c = coco.get(m if m!="qrealign_frozen" else "raw_quality")
        if c:
            point(human,i+.13,c,("srcc","ci_low","ci_high"),"#009E73","^")
    human.set_xlabel("Spearman correlation with human scores")
    handles = [Line2D([],[],color=c,marker=s,linestyle="none",label=l)
               for c,s,l in [(BLUE,"o","Kodak, two raters"),("#009E73","^","COCO, one rater")]]
    human.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,-.28),ncol=2,
                 fontsize=8,frameon=False,handletextpad=.2,columnspacing=.8)
    for ax,subtitle in zip((omni,kodak,human),
                           ("333 images / 256 source groups","1,920 images / 24 sources","132 Kodak images / 73 COCO images")):
        ax.text(0,1.18,subtitle,transform=ax.transAxes,fontsize=9,color="#505050")
    figure.savefig(HERE/"evaluator-validity.pdf", bbox_inches="tight")
    figure.savefig(HERE/"evaluator-validity.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


if __name__=="__main__":
    main()
