"""Join verified reconstruction metrics with the archived frozen scores by source, style and rate."""
import argparse
import itertools
from pathlib import Path

import numpy as np

from baseline import KEY, SOURCES, STYLES, TAGS, read, validate_grid, write_rows

FR = ("psnr_db", "ssim", "ms_ssim", "ms_ssim_rgb", "dists", "lpips_cpu", "dino_mix")
NR = ("nr_r03_target_style_score", "csd_top1", "official_topiq_nr_cpu", "liqe_cpu")


def summarize(full, frozen, directory):
    pixels, history = read(full), read(frozen)
    for rows in (pixels, history):
        validate_grid(rows, TAGS)
    def key(row):
        return tuple(row[k] for k in KEY)
    by_key = {key(row): row for row in history}
    joined = {}
    for row in pixels:
        original = by_key[key(row)]
        for column in ("installed_bpp", "first_use_bpp"):
            if abs(float(original[column]) - float(row[column])) > 1e-12:
                raise ValueError((key(row), column))
        # A4 stores the frozen CSD rank. A6 adds the indicator for rank one.
        rank = int(original["target_rank_cpu"])
        if not 1 <= rank <= 22:
            raise ValueError((key(row), rank))
        top1 = int(rank == 1)
        if original["csd_top1"] and float(original["csd_top1"]) != top1:
            raise ValueError((key(row), "csd_top1"))
        joined[key(row)] = {**original, **row, "csd_top1":top1}
    def cube(column):
        return np.asarray([[[float(joined[(s, y, t)][column]) for t in TAGS] for y in STYLES] for s in SOURCES])
    metrics = {field:cube(field) for field in ("installed_bpp", "first_use_bpp", *FR, *NR)}
    if not all(np.isfinite(arr).all() for arr in metrics.values()):
        raise ValueError("Nonfinite measurement")
    means = {field: arr.mean(axis=1).mean(axis=0) for field,arr in metrics.items()}
    write_rows(directory / "baseline_summary_by_rate.csv",
               [dict(tag=t, sources=len(SOURCES), styles=len(STYLES), **{k:a[i] for k,a in means.items()}) for i,t in enumerate(TAGS)])
    detail = []
    for j, style in enumerate(STYLES):
        for field in FR:
            a = metrics[field][:,j,:]
            direction = -1 if field in ("dists", "lpips_cpu") else 1
            delta = a[:,-1] - a[:,TAGS.index("R015")]
            detail.append(dict(style=style, metric=field, R015_to_R220_delta=delta.mean(),
                               adjacent_improved_fraction=(direction*np.diff(a,axis=1)>0).mean(),
                               endpoint_improved_fraction=(direction*delta>0).mean()))
    write_rows(directory / "baseline_monotonicity_by_style.csv", detail)
    paired = []
    for tags in (TAGS, ["R015","R020","R035","R055","R080","R120","R160","R220"]):
        pairs = list(itertools.combinations([TAGS.index(t) for t in tags],2))
        lo, hi = zip(*pairs)
        improved = metrics["dino_mix"][:,:,hi] > metrics["dino_mix"][:,:,lo]
        decline = metrics["nr_r03_target_style_score"][:,:,hi] < metrics["nr_r03_target_style_score"][:,:,lo]
        count = (improved & decline).sum()
        paired.append(dict(rates=len(tags), pairs=improved.size, dino_improved=improved.sum(),
                           conflicts=count, fraction_given_dino_improvement=count/improved.sum()))
    write_rows(directory / "baseline_style_conflicts.csv", paired)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("full","frozen","output-dir"):
        p.add_argument("--"+flag,required=True,type=Path)
    args=p.parse_args()
    summarize(args.full,args.frozen,args.output_dir)
