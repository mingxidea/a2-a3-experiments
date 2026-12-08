"""Estimate paired differences between A3 and each strict-budget codec setting on Kodak24."""
import argparse
import csv
from pathlib import Path
import numpy as np

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a4",type=Path,required=True)
    args=ap.parse_args()
    dest=Path(__file__).resolve().parent
    a3=read(args.a4)
    slices=read(dest/"table2_budget_slices_8rate.csv")
    scores=[r for path in sorted(dest.glob("extension*_dino.csv")) for r in read(path)]
    sources=sorted({r["source"] for r in a3})
    boot=np.random.default_rng(20261208).integers(0,24,size=(10000,24))
    outputs=[]
    for row in slices:
        b=float(row["budget"])
        codec=row["codec"]
        if b not in (.015,.02) or row["metric"]!="dino_mix" or codec=="A3R3 New10":
            continue
        selected={r["source"]:float(r["dino_mix"]) for r in scores
                  if r["codec"].removesuffix("_resampled")==codec and r["setting"]==row["setting"]}
        assert set(selected)==set(sources)
        paired=[]
        for source in sources:
            within=[float(r["dino_mix"]) for r in a3 if r["source"]==source and float(r["target_bpp"])==b]
            assert len(within)==10
            paired.append(np.mean(within)-selected[source])
        paired=np.array(paired)
        lo,hi=np.quantile(paired[boot].mean(1),(.025,.975))
        outputs.append(dict(budget=b,codec=codec,setting=row["setting"],sources=24,metric="dino_mix",
                            mean_A3_minus_codec=paired.mean(),ci95_low=lo,ci95_high=hi,A3_wins_sources=int((paired>0).sum())))
    with (dest/"paired_lowrate_content.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(outputs[0]))
        w.writeheader()
        w.writerows(outputs)
    assert len(outputs)==6
    print(*outputs,sep="\n")
if __name__=="__main__":
    main()

