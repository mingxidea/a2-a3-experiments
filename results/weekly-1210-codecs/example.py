"""Render the first Kodak source with the globally selected configurations."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from PIL import Image

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]


def read(p):
    with p.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests",type=Path,nargs="+")
    args=parser.parse_args()
    rows=[r for p in args.manifests for r in read(p) if r["source"]=="kodim01"]
    for r in rows:
        if r["codec"]=="LIC-TCM-resampled":
            r["codec"]="LIC-TCM"
    selected={r["codec"]:r["setting"] for r in read(OUT/"strict-budget.csv")
              if float(r["budget"])==.015 and r["setting"]}
    panels=[("Source photograph","Kodak 01",ROOT/rows[0]["reference"])]
    for family in ("AEIC-SE","MS-ILLM","LALIC","LIC-TCM","RDEIC"):
        row=next((r for r in rows if r["codec"]==family and r["setting"]==selected.get(family)),None)
        if row:
            panels.append((family,f"{row['setting']}   |   {float(row['bpp']):.5f} bpp",ROOT/row["image"]))
    fig,axes=plt.subplots(2,3,figsize=(12,6.5))
    for ax in axes.ravel():
        ax.axis("off")
    for ax,(family,label,path) in zip(axes.ravel(),panels):
        with Image.open(path) as image:
            ax.imshow(image.convert("RGB"))
        ax.set_title(f"{family}    {label}",fontsize=10,loc="left")
    fig.suptitle("Reconstructing Kodak 01 under a 0.015 bpp per-image limit",x=.026,ha="left",fontsize=16)
    fig.text(.026,.022,"Settings selected by mean DINOv2-Spatial on all 24 sources. Labels give the complete-file rate for this image.",fontsize=10)
    fig.subplots_adjust(left=.025,right=.985,top=.90,bottom=.08,hspace=.19,wspace=.06)
    fig.savefig(OUT/"kodak01-reconstructions.png",dpi=165)


if __name__=="__main__":
    main()
