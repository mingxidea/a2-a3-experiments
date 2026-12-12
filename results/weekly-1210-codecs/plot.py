"""Plot observed 24-source mean rate and reconstruction quality."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, FixedLocator

OUT = Path(__file__).resolve().parent
FAMILIES = {
    "LALIC": ("LALIC", "#11648a", "o"),
    "LIC-TCM": ("LIC-TCM", "#178265", "^"),
    "AEIC-SE": ("AEIC-SE", "#be5d15", "s"),
    "MS-ILLM": ("MS-ILLM", "#8e4e84", "D"),
    "A3-installed": ("A3, installed", "#383e4a", "x"),
    "RDEIC": ("RDEIC", "#a3293a", "P"),
}


def main():
    with (OUT / "fixed-settings.csv").open(encoding="utf-8-sig") as stream:
        data = list(csv.DictReader(stream))
    plt.rcParams.update({"font.size":10, "pdf.fonttype":42, "axes.spines.top":False,
                         "axes.spines.right":False, "axes.edgecolor":"#808584"})
    fig, axes = plt.subplots(1,2,figsize=(10,4.5))
    handles = []
    for family, (label, color, marker) in FAMILIES.items():
        rows = [r for r in data if r["codec"]==family and r.get("dino_mix")]
        if not rows:
            continue
        handles.append(Line2D([],[],color=color,marker=marker,linestyle="none",label=label))
        for resized in (False,True):
            points = [r for r in rows if any(x in r["setting"].lower() for x in ("bicubic","1of","scale","1over","down","s1_","-s1","_s1"))==resized]
            points.sort(key=lambda r:float(r["mean_bpp"]))
            for axis, metric in zip(axes, ("psnr_db","dino_mix")):
                x = [float(r["mean_bpp"]) for r in points if r.get(metric)]
                y = [float(r[metric]) for r in points if r.get(metric)]
                axis.plot(x,y,color=color,marker=marker,markersize=5,linewidth=1,
                          linestyle="--" if resized else "-", markerfacecolor="white" if resized else color)
    for axis,label in zip(axes, ("RGB PSNR (dB)","DINOv2-Spatial similarity")):
        axis.set_xscale("log")
        axis.set_xlabel("Mean complete-file rate (bpp)")
        axis.set_ylabel(label)
        axis.xaxis.set_major_locator(FixedLocator([.002,.005,.01,.02,.05,.1,.2]))
        axis.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}"))
        axis.grid(axis="y",color="#dbddde",linewidth=.6)
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,1.0),ncol=len(handles),frameon=False)
    fig.text(.1,.055,"Open markers and dashed lines denote external resizing. Each point averages the same 24 Kodak sources.",fontsize=9)
    fig.text(.1,.016,"A3 averages ten requested styles per source. A point's mean rate can be lower than its largest packet rate.",fontsize=9)
    fig.subplots_adjust(left=.09,right=.985,bottom=.245,top=.855,wspace=.32)
    for ext in ("png","pdf"):
        fig.savefig(OUT/("kodak24-rate-quality."+ext),dpi=190)


if __name__=="__main__":
    main()
