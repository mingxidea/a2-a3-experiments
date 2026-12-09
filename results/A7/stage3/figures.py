"""Stage 3 historical overlay, guardrails, measured codec budgets and fixed visual cases."""
from pathlib import Path
from tempfile import NamedTemporaryFile
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from PIL import Image

COLORS={"archive":"#465d70","A7":"#a24817","vtm_yuv444":"#268683",
        "mbt2018":"#625ab2","cheng2020-anchor":"#8b8439"}
LABELS={"archive":"Static A3/A6","A7":"Locked A7","vtm_yuv444":"VTM 4:4:4",
        "mbt2018":"MBT2018","cheng2020-anchor":"Cheng2020-A"}
FR=(("dino_mix","DINOv2 spatial mix ↑"),("lpips_cpu","LPIPS ↓"),("clip_i_cpu","CLIP-I ↑"),
    ("psnr_db","PSNR (dB) ↑"),("ssim","SSIM ↑"),("dists","DISTS ↓"))
GUARD=(("nr_r03_target_style_score","Target-style R03 ↑"),("csd_top1","CSD top-1 fraction ↑"),
       ("official_topiq_nr_cpu","Official TOPIQ-NR ↑"),("liqe_cpu","LIQE ↑"),
       ("style_conflict_given_dino_gain","Conditional style conflict ↓"))


def save(fig,out,stem,formats=("png","pdf")):
    for ext in formats:
        with NamedTemporaryFile(dir=out,suffix=".tmp",delete=False) as handle:
            tmp=Path(handle.name)
        try:
            fig.savefig(tmp,format=ext,dpi=300,bbox_inches="tight",facecolor="white")
            os.replace(tmp,out/f"{stem}.{ext}")
        finally:
            tmp.unlink(missing_ok=True)
    plt.close(fig)


def style_axis(ax,title,xlabel="Installed rate (bpp)"):
    ax.set_xscale("log")
    ax.set_title(title,loc="left",fontsize=11,fontweight="semibold")
    ax.set_xlabel(xlabel,fontsize=9)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda n,_:f"{n:g}"))
    ax.grid(axis="y",lw=.5,alpha=.3)
    ax.spines[["top","right"]].set_visible(False)


def line(ax,x,y,label):
    ax.plot(x,y,color=COLORS[label],ls="--" if label=="archive" else "-",lw=1.65,
            marker="o",ms=3,label=LABELS[label])


def curves(summary,root,fields,stem,title):
    fig,axs=plt.subplots(2,3,figsize=(12,6.3),layout="constrained")
    for ax,(metric,title_metric) in zip(axs.flat,fields):
        for label in ("archive","A7"):
            rows=[r for r in summary if r["receiver"]==label and r[metric] is not None]
            x=[r["installed_bpp"] for r in rows]
            line(ax,x,[r[metric] for r in rows],label)
            if rows and metric+"_lo" in rows[0]:
                ax.fill_between(x,[r[metric+"_lo"] for r in rows],[r[metric+"_hi"] for r in rows],
                                color=COLORS[label],alpha=.10,lw=0)
        ax.set_xticks([.0025,.005,.015,.055,.12,.22])
        style_axis(ax,title_metric)
    for ax in list(axs.flat)[len(fields):]:
        ax.set_axis_off()
    axs.flat[0].legend(fontsize=8,frameon=False)
    fig.suptitle(title+"\nSource-cluster 95% intervals · 10,000 bootstrap draws",fontsize=13,fontweight="semibold")
    save(fig,root,stem)


def figures(summary,report,budget,root):
    curves(summary,root,FR,"fig_a7_01_full_reference_vs_baseline","Full-reference quality · Kodak24 × 10 styles")
    curves(summary,root,GUARD,"fig_a7_02_style_nr_guardrail","Style and no-reference quality · Kodak24 × 10 styles")
    fig,axs=plt.subplots(2,2,figsize=(9.8,6.3),layout="constrained")
    for ax,(field,title) in zip(axs.flat,(FR[0],FR[1],GUARD[2],GUARD[3])):
        for label in COLORS:
            vals=[r for r in budget if r["codec"]==label]
            if vals:
                line(ax,[r["budget"] for r in vals],[r[field] for r in vals],label)
        style_axis(ax,title,"Maximum bit budget (bpp)")
        ax.set_xticks([.005,.015,.055,.12,.22])
    axs.flat[0].legend(fontsize=8,frameon=False)
    fig.suptitle("Best DINO-mix setting within each budget · full 24-source coverage",fontsize=13)
    save(fig,root,"fig_a7_04_codec_budgets")


def montage(old,new,root):
    """Cases fixed before examining Stage 3 outcomes; all four pilot style families appear."""
    cases=(("kodim03","Oil_Painting"),("kodim03","Origami"),("kodim23","Vector"),("kodim23","Rick_Morty"))
    tags=("R_text","R015","R055","R120","R220")
    fig=plt.figure(figsize=(13,12.8),layout="constrained")
    groups=fig.subfigures(len(cases),1)
    def tile(ax,path):
        with Image.open(path) as image:
            image=image.convert("RGB")
            image.thumbnail((650,650),Image.Resampling.LANCZOS)
            ax.imshow(np.asarray(image))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
    for sub,(s,sty) in zip(groups,cases):
        sub.suptitle(f"{s}  ·  {sty.replace('_',' ')}",x=.035,ha="left",fontsize=12,fontweight="bold")
        grid=sub.add_gridspec(2,6)
        ref=sub.add_subplot(grid[:,0])
        tile(ref,old[s,sty,tags[0]]["reference"])
        ref.set_title("Source",fontsize=9)
        for j,t in enumerate(tags):
            for i,(table,label) in enumerate(((old,"Static"),(new,"A7"))):
                ax=sub.add_subplot(grid[i,j+1])
                tile(ax,table[s,sty,t]["image"])
                if i==0:
                    ax.set_title(t,fontsize=9)
                if j==0:
                    ax.set_ylabel(label,fontsize=9)
    save(fig,root,"fig_a7_03_visual_comparison_kodim03_kodim23",("png",))
