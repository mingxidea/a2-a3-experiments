"""Conditional residual rank correlation after fixing Omni author category."""
from collections import defaultdict
import numpy as np
from scipy.stats import rankdata
from compare_omni import NAMES, STYLES, extract, group_draws
from score_omni import OUT, write

REPS = 2000


def statistic(y, x, category):
    a = np.empty_like(y, dtype=float)
    b = np.empty_like(x, dtype=float)
    for c in np.unique(category):
        at = category == c
        count = np.sum(at)
        a[at] = (rankdata(y[at], axis=0) - (count + 1)/2)/count
        b[at] = (rankdata(x[at], axis=0) - (count + 1)/2)/count
    a = a[:,None,:]
    return (a*b).sum(axis=0)/np.sqrt(((a*a).sum(axis=0)*(b*b).sum(axis=0)))


def main():
    manifest, out, _, _ = extract()
    available = [m for m in NAMES if len(out[m]) == len(manifest)]
    assert len(available)==len(NAMES), "Expected complete model panel"
    label = np.array([[int(r[f"label_{s}"]) for s in STYLES] for r in manifest])
    predictions = np.array([[out[m][r["id"]] for m in available] for r in manifest])
    category = np.array([r["author_style"] for r in manifest])
    groups = defaultdict(list)
    for i,r in enumerate(manifest):
        groups[r["group"]].append(i)
    point = statistic(label,predictions,category)
    boot = np.stack([statistic(label[ix],predictions[ix],category[ix]) for ix in group_draws(groups,REPS)])
    assert np.isfinite(point).all() and np.isfinite(boot).all()
    rows=[]
    r03=available.index("r03")
    for j,m in enumerate(available):
        for i,persona in enumerate(("macro",*STYLES)):
            if i==0:
                v=point[j].mean()
                b=boot[:,j].mean(axis=1)
                baseline=boot[:,r03].mean(axis=1)
                delta=point[r03].mean()-v
            else:
                v=point[j,i-1]
                b=boot[:,j,i-1]
                baseline=boot[:,r03,i-1]
                delta=point[r03,i-1]-v
            low,high=np.quantile(b,[.025,.975])
            dlo,dhi=np.quantile(baseline-b,[.025,.975])
            rows.append(dict(model=m,persona=persona,srcc=v,ci95_low=low,ci95_high=high,
                             r03_minus_model=delta,paired_ci95_low=dlo,paired_ci95_high=dhi,
                             n=len(manifest),author_categories=len(set(category)),source_groups=len(groups)))
    write(OUT/"within-author-category-spearman.csv",rows)
    for row in rows:
        if row["persona"]=="macro": print(row["model"], row["srcc"], row["ci95_low"], row["ci95_high"])


if __name__=="__main__":
    main()

