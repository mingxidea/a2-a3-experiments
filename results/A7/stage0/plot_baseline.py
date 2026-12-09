"""Plot paired native-size reconstruction changes against measured installed bpp."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from baseline import SOURCES, STYLES, TAGS, validate_grid


def plot(csv_path, out_dir):
    with csv_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    validate_grid(rows,TAGS)
    index = {(r["source"],r["style"],r["tag"]):r for r in rows}
    def array(field):
        return np.asarray([[[float(index[s,y,t][field]) for t in TAGS] for y in STYLES] for s in SOURCES])
    x = array("installed_bpp").mean(axis=(0,1))
    draws = np.random.default_rng(20261208).integers(len(SOURCES),size=(10000,len(SOURCES)))
    fig, axes = plt.subplots(2,2,figsize=(9.6,6.6),sharex=True)
    metrics = [("psnr_db","PSNR gain (dB)",1),("ssim","SSIM gain",1),
               ("ms_ssim","MS-SSIM gain (luminance)",1),("dists","DISTS reduction", -1)]
    for ax,(field,label,direction) in zip(axes.flat,metrics):
        a = array(field)
        source_deltas = direction * (a-a[:,:,:1]).mean(axis=1)
        lo,hi = np.percentile(source_deltas[draws].mean(axis=1),[2.5,97.5],axis=0)
        ax.axhline(0, color="#777777", lw=.7)
        ax.fill_between(x,lo,hi,color="#bfd7ec",alpha=.78,linewidth=0)
        ax.plot(x,source_deltas.mean(axis=0),color="#155485",lw=1.8,marker="o",ms=3.5)
        ax.set_xscale("log")
        ax.set_title(label,loc="left",fontsize=12)
        ax.set_xticks([.0025,.005,.01,.02,.05,.1,.22])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda n,_:f"{n:g}"))
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",color="#e2e7eb",lw=.7)
        ax.set_axisbelow(True)
    for ax in axes[1]:
        ax.set_xlabel("Installed bit rate (bpp, log scale)")
    fig.subplots_adjust(top=.86,bottom=.17,left=.09,right=.98,hspace=.33,wspace=.25)
    fig.text(.09,.955,"Reconstruction gains over the caption-only anchor",fontsize=16,weight="bold")
    fig.text(.09,.905,"Archived static receiver  |  24 Kodak sources × 10 styles  |  12 measured rates",fontsize=10)
    fig.text(.09,.055,"Shading: paired 95% intervals from 10,000 source-cluster bootstrap draws. Higher values indicate improvement.",fontsize=9)
    for ext in ("png","pdf"):
        path=out_dir / f"baseline_paired_gains.{ext}"
        tmp=path.with_suffix(".tmp")
        fig.savefig(tmp,format=ext,dpi=300)
        tmp.replace(path)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True,type=Path)
    p.add_argument("--out-dir",required=True,type=Path)
    args=p.parse_args()
    plot(args.input,args.out_dir)
