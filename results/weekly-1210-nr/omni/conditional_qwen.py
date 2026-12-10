"""Evaluate the Qwen main prompt on its valid Omni cases without changing base results."""
from collections import defaultdict
import json
import numpy as np
from scipy.stats import rankdata

from compare_omni import NAMES, extract, group_draws
from score_omni import OUT, STYLES, sha, write

REPS = 2000
QWEN = OUT.parent / "qwen/official-qwen3-vl-2b.jsonl"


def midrank(x):
    order = np.argsort(x, axis=0)
    sorted_x = np.take_along_axis(x, order, axis=0)
    index = np.arange(len(x)).reshape((len(x),) + (1,) * (x.ndim - 1))
    change = np.concatenate((np.ones_like(sorted_x[:1], dtype=bool),
                            sorted_x[1:] != sorted_x[:-1]), axis=0)
    first = np.maximum.accumulate(np.where(change, index, 0), axis=0)
    end = np.concatenate((change[1:], np.ones_like(change[:1], dtype=bool)), axis=0)
    last = np.minimum.accumulate(np.where(end, index, len(x) - 1)[::-1], axis=0)[::-1]
    return np.take_along_axis((first + last + 2) / 2, np.argsort(order, axis=0), axis=0)


def centered(y, x, category):
    a, b = np.empty_like(y,dtype=float), np.empty_like(x,dtype=float)
    for label in np.unique(category):
        ix=category==label
        n=ix.sum()
        a[ix]=(midrank(y[ix])-(n+1)/2)/n
        b[ix]=(midrank(x[ix])-(n+1)/2)/n
    return a,b


def corr(a,b,center=True):
    if center:
        a=a-a.mean(axis=0)
        b=b-b.mean(axis=0)
    a=a[:,None,:]
    return (a*b).sum(axis=0)/np.sqrt((a*a).sum(axis=0)*(b*b).sum(axis=0))


def metric(y,x,g):
    return np.stack((corr(midrank(y),midrank(x)),corr(*centered(y,x,g),center=False)))


def main():
    manifest, scores, _, _ = extract()
    y_id={r["id"]:r for r in manifest}
    q={}
    attempts=0
    for line in QWEN.read_text(encoding="utf-8-sig").splitlines():
        obj=json.loads(line)
        if obj["variant"]!="original_order":
            continue
        r=y_id[obj["id"]]
        assert obj["image_sha256"]==r["image_sha256"]
        assert obj["id"] not in q
        attempts+=1
        ratings=obj["ratings"]
        if isinstance(ratings,dict) and set(ratings)==set(STYLES) and all(
                type(ratings[s]) is int and 1<=ratings[s]<=10 for s in STYLES):
            q[obj["id"]]=[ratings[s] for s in STYLES]
        else:
            q[obj["id"]]=None
    assert attempts==len(manifest)==len(q)==333, f"Expected complete source roster, found {attempts}"
    aligned=[r for r in manifest if q[r["id"]] is not None]
    assert len(aligned)>0
    models=["qwen",*NAMES]
    y=np.array([[int(r[f"label_{s}"]) for s in STYLES] for r in aligned])
    x=np.array([[q[r["id"]],*[scores[m][r["id"]] for m in NAMES]] for r in aligned])
    g=np.array([r["author_style"] for r in aligned])
    clusters=defaultdict(list)
    for i,r in enumerate(aligned):
        clusters[r["group"]].append(i)
    assert np.array_equal(midrank(y),rankdata(y,axis=0)) and np.array_equal(midrank(x),rankdata(x,axis=0))
    values=metric(y,x,g)
    bootstrap=np.array([metric(y[ix],x[ix],g[ix]) for ix in group_draws(clusters,REPS)])
    assert np.isfinite(values).all() and np.isfinite(bootstrap).all()
    rows=[]
    r03=models.index("r03")
    for j,name in enumerate(models):
        for s,style in enumerate(("macro",*STYLES)):
            row=dict(model=name,persona=style,n=len(aligned),n_attempted=attempts,
                     source_groups=len(clusters),author_categories=len(set(g)))
            for k,key in enumerate(("pooled","within_author_category")):
                p=values[k,j].mean() if s==0 else values[k,j,s-1]
                p_r03=values[k,r03].mean() if s==0 else values[k,r03,s-1]
                b=bootstrap[:,k,j].mean(axis=1) if s==0 else bootstrap[:,k,j,s-1]
                b_r03=bootstrap[:,k,r03].mean(axis=1) if s==0 else bootstrap[:,k,r03,s-1]
                lo,hi=np.quantile(b,[.025,.975])
                dlo,dhi=np.quantile(b_r03-b,[.025,.975])
                row.update({f"{key}_srcc":p,f"{key}_ci95_low":lo,f"{key}_ci95_high":hi,
                            f"{key}_r03_minus_model":p_r03-p,
                            f"{key}_paired_ci95_low":dlo,f"{key}_paired_ci95_high":dhi})
            rows.append(row)
    write(OUT/"qwen-aligned-author-category-spearman.csv",rows)
    (OUT/"qwen-aligned-author-category-receipt.json").write_text(json.dumps(
        dict(input_sha256=sha(QWEN),variant="original_order",attempts=attempts,
             valid=len(aligned),missing=attempts-len(aligned),replicates=REPS,
             methods=models, table_sha256=sha(OUT/"qwen-aligned-author-category-spearman.csv")),indent=2)+"\n",encoding="utf8")
    for r in rows:
        if r["persona"]=="macro" and r["model"] in ("qwen","r03","liqe","official_nr"):
            print(r)


if __name__=="__main__":
    main()

