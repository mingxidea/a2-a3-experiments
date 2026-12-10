"""Reconstruct the active two-rater MOS and audit technical NR scores on matching image bytes."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr, kendalltau

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
H = ROOT / "results/omni22/nr-rigor-v3/human"
KEY = ROOT / "results/omni22/nr-rigor-v2/blind/key-b.csv"


def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def corr(x,y):
    if len(np.unique(x)) == 1 or len(np.unique(y)) == 1:
        return None,None,None
    return (float(spearmanr(x,y)[0]),float(pearsonr(x,y)[0]),float(kendalltau(x,y)[0]))


def kappa(x,y):
    table = np.zeros((5,5))
    np.add.at(table, (np.array(x,dtype=int)-1,np.array(y,dtype=int)-1), 1)
    p = table/table.sum()
    null = np.outer(p.sum(axis=1),p.sum(axis=0))
    weights = (np.arange(5)[:,None]-np.arange(5)[None,:])**2
    return 1-(weights*p).sum()/(weights*null).sum()


def bootstrap_spearman(x, y, source, draws, include_valid=False):
    if np.ptp(x) == 0:
        return (None,None,0) if include_valid else (None,None)
    groups = np.eye(draws.shape[0])[source]
    w = groups @ draws
    def ranks(a):
        left,right = a[:,None],a[None,:]
        # A source draw may repeat all its observations. Ties use midranks.
        return (((left > right) + .5*(left == right)) @ groups) @ draws - w.sum(axis=0)/2
    a,b = ranks(x),ranks(y)
    with np.errstate(divide="ignore",invalid="ignore"):
        v = (a*b*w).sum(axis=0) / np.sqrt((a*a*w).sum(axis=0)*(b*b*w).sum(axis=0))
    finite = v[np.isfinite(v)]
    low,high = np.quantile(finite,[.025,.975]).tolist() if len(finite) else (None,None)
    return (low,high,len(finite)) if include_valid else (low,high)


def main():
    active = json.loads((H/"active-evaluation.json").read_bytes())
    assert active["included_submission_numbers"] == [2,3]
    key = {r["id"]:r for r in read(KEY)}
    items = [r for r in key.values() if r["id"] == r["first_id"]]
    repeats = [r for r in key.values() if r["id"] != r["first_id"]]
    assert (len(items),len(repeats)) == (132,24)
    panels = []
    retests = {}
    for sub in active["included_submissions"]:
        p = H/sub["file"]
        assert sha(p) == sub["sha256"]
        votes = {r["id"]:int(r["score"]) for r in read(p)}
        assert votes.keys() == key.keys() and all(1<=v<=5 for v in votes.values())
        panels.append(np.array([votes[r["id"]] for r in items]))
        retests[sub["analysis_rater_id"]] = float(kappa([votes[r["first_id"]] for r in repeats],
                                                        [votes[r["id"]] for r in repeats]))
    mos = np.mean(panels,axis=0)
    archived = {r["sha256"]:r for r in read(H/"analyses"/active["analysis_id"]/"first-human-scores.csv")}
    assert np.array_equal(mos,[float(archived[r["sha256"]]["human_mean"]) for r in items])
    locked = {r["sha256"]:r for r in read(H/"locked-panel.csv")}
    fresh = {r["sha256"]:r for r in read(OUT/"topiq_scores.csv")}
    hashes = set(locked)
    assert hashes == set(fresh) == set(archived) and len(hashes) == len(items)
    for h,r in locked.items():
        r.update(fresh[h])
    models = [k for k in next(iter(locked.values())) if k not in ("source","sha256","style")]
    sources,ix = np.unique([r["source"] for r in items],return_inverse=True)
    reps = 3000
    rng = np.random.default_rng(121003)
    draws = rng.multinomial(len(sources),np.full(len(sources),1/len(sources)),size=reps).T
    rows = []
    archived_metrics = {r["model"]:r for r in read(H/"analyses"/active["analysis_id"]/"model-metrics.csv")
                        if r["rater"] == "human_mean"}
    for model in models:
        x = np.array([float(locked[r["sha256"]][model]) for r in items])
        srcc,plcc,krcc = corr(x,mos)
        if model in archived_metrics and srcc is not None:
            assert abs(srcc-float(archived_metrics[model]["srcc"])) < 1e-8
        lo,hi = bootstrap_spearman(x,mos,ix,draws)
        rows.append(dict(model=model,srcc=srcc,source_low=lo,source_high=hi,
                         plcc=plcc,krcc=krcc,mae=np.abs(x-mos).mean()))
    with (OUT/"metrics.csv").open("w",newline="",encoding="utf8") as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    omni = {r["target_sha256"] for r in read(ROOT/"results/A3/new10-pipeline/style_topiq_test_predictions.csv")}
    kodak = {r["image_sha256"] for r in read(ROOT/"a6work/kodak24_8rate_full_metrics_r03.csv")}
    result = dict(images=len(items),sources=len(sources),styles=len({r["style"] for r in items}),
                  raters=2,retests_per_rater=len(repeats),retest_quadratic_kappa=retests,
                  between_quadratic_kappa=float(kappa(*panels)),between_srcc=corr(*panels)[0],
                  between_exact=float(np.mean(panels[0]==panels[1])),source_bootstrap_draws=reps,
                  active_analysis_id=active["analysis_id"],omni333_exact_image_overlap=len(hashes&omni),
                  kodak1920_exact_image_overlap=len(hashes&kodak))
    (OUT/"audit.json").write_text(json.dumps(result,indent=2),encoding="utf8")


if __name__ == "__main__":
    main()
