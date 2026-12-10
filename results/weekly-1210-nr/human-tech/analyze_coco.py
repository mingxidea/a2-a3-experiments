"""Measure technical MOS alignment on the separate 73-image, single-rater COCO panel."""
import csv
import numpy as np

from analyze import OUT, ROOT, bootstrap_spearman, corr, read


def main():
    archived = ROOT/"results/omni22/human-review-20261120/2521f3b1baa3"
    humans = read(archived/"quality.csv")
    votes = {r["task_id"]:r for r in read(archived/"ratings-original.csv") if r["kind"]=="quality"}
    fresh = {r["id"]:r for r in read(OUT/"coco73_scores.csv")}
    assert len(humans)==len(fresh)==73
    for r in humans:
        vote = votes[r["task_id"]]
        assert vote["reviewer_type"]=="human" and float(vote["score"])==float(r["human_score"])
        p = fresh[r["task_id"]]
        assert r["image_sha256"]==p["image_sha256"]
        r.update(p)
    rows = []
    for scope in ("all","test"):
        group = [r for r in humans if scope=="all" or r["split"]=="test"]
        sources,ix = np.unique([r["group"] for r in group],return_inverse=True)
        draws = np.random.default_rng(121004).multinomial(len(sources),np.ones(len(sources))/len(sources),size=3000).T
        for field in ("official_topiq_nr","tech_topiq_nr","raw_quality","simulated_quality"):
            x = np.array([float(r[field]) for r in group])
            y = np.array([float(r["human_score"]) for r in group])
            srcc,plcc,krcc = corr(x,y)
            low,high,valid = bootstrap_spearman(x,y,ix,draws,include_valid=True)
            rows.append(dict(scope=scope,n=len(group),sources=len(sources),
                             model=field,srcc=srcc,plcc=plcc,krcc=krcc,ci_low=low,ci_high=high,
                             source_draws=draws.shape[1],valid_draws=valid))
    with (OUT/"coco73_metrics.csv").open("w",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
