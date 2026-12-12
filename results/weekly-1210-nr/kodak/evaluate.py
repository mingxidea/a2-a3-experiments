"""Test target conditioning, within-request image sensitivity, and metadata shortcuts."""
import csv
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
FULL = REPO / "results/A7/metrics-and-complexity/kodak24_12rate_complete_all_metrics.csv"
EIGHT = REPO / "a6work/kodak24_8rate_full_metrics_r03.csv"
BLIND = REPO / "results/A5/human-rate-audit/human_rate_audit_pairs_key.csv"
SOURCES = ["kodim%02d" % n for n in range(1, 25)]
TAGS = "R015 R020 R035 R055 R080 R120 R160 R220".split()
STYLES = "Vector Pop_Art LEGO Line Poly Origami Oil_Painting 3D_Chibi Rick_Morty Ghibli".split()
MODELS = {"R03_target": "nr_r03_target_style_score", "Official_TOPIQ_NR": "official_topiq_nr_cpu",
          "LIQE": "liqe_cpu", "QualiCLIP": "qualiclip", "Q-ReAlign": "qrealign"}
REPS = 2000


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def bind():
    def key(row):
        return tuple(row[k] for k in ("source", "tag", "style"))
    full = {key(r): r for r in read(FULL)}
    cells = {key(r): r for r in read(EIGHT)}
    assert len(full) == 2880 and set(cells) == set(product(SOURCES, TAGS, STYLES))
    assert len({r["image_sha256"] for r in cells.values()}) == 1920
    for k, r in cells.items():
        f = full[k]
        for col in ("image_sha256", "reference_sha256"):
            assert r[col] == f[col]
        for col in ("installed_bpp", "official_topiq_nr_cpu", "liqe_cpu", "nr_r03_target_style_score"):
            assert abs(float(r[col]) - float(f[col])) < 1e-7
        assert float(r["nr_r03_prediction_" + r["style"]]) == float(r["nr_r03_target_style_score"])
        for c in ("qualiclip", "qrealign"):
            r[c] = f[c]
        assert all(np.isfinite(float(r[c])) for c in [*MODELS.values(), "csd_cpu"])
    return cells


def retrieval(cells, samples):
    # For each requested head, score the same ten actual output images.
    per_style, summary, winner_cells = [], [], []
    for model, field in MODELS.items():
        winner_counts = np.zeros((len(STYLES),len(STYLES)))
        wins = np.zeros((24, 8, 10))
        top = np.zeros_like(wins)
        for i, source in enumerate(SOURCES):
            for j, tag in enumerate(TAGS):
                block = [cells[source, tag, style] for style in STYLES]
                for k, target in enumerate(STYLES):
                    col = "nr_r03_prediction_" + target if model == "R03_target" else field
                    scores = np.array([float(r[col]) for r in block])
                    other = np.delete(scores, k)
                    wins[i,j,k] = ((scores[k] > other) + 0.5 * (scores[k] == other)).mean()
                    top[i,j,k] = (scores[k] == scores.max()) / np.sum(scores == scores.max())
                    winner_counts[k] += (scores == scores.max()) / np.sum(scores == scores.max())
        for k, target in enumerate(STYLES):
            per_style.append(dict(model=model, target=target, source_rate_blocks=192,
                                  pair_win=float(wins[:,:,k].mean()), top1=float(top[:,:,k].mean())))
            assert np.isclose(winner_counts[k].sum(),192)
            if model=="R03_target":
                for idx,rendered in enumerate(STYLES):
                    winner_cells.append(dict(target=target,chosen_output_style=rendered,
                                             winner_count=winner_counts[k,idx],blocks=192))
        means = wins.mean(axis=(1,2))
        lo, hi = np.quantile(np.mean(means[samples], axis=1), [.025,.975])
        summary.append(dict(model=model, pair_win=float(means.mean()), low=lo, high=hi, top1=top.mean()))
        if model != "R03_target":
            assert np.isclose(means, .5).all() and np.isclose(top.mean(), .1)
    write("retrieval.csv", summary)
    write("retrieval_by_style.csv", per_style)
    write("r03_top1_choices.csv",winner_cells)


def weighted_rank_matrix(values):
    # Input (style x rate strata, 24 sources). Store midrank contribution of each donor source.
    left, right = values[:,:,None], values[:,None,:]
    return ((left > right) + .5 * (left == right)).reshape(-1, len(SOURCES))


def within_rho(a, b, weights):
    # Each cluster draw re-ranks the duplicated scores within each stratum, including ties.
    n = len(SOURCES)
    ca = np.dot(a, weights.T).reshape(-1, n, len(weights)) - n/2
    cb = np.dot(b, weights.T).reshape(ca.shape) - n/2
    w = weights.T[None,:,:]
    return (ca*cb*w).sum(axis=(0,1)) / np.sqrt((ca*ca*w).sum(axis=(0,1)) * (cb*cb*w).sum(axis=(0,1)))


def within_and_shortcuts(cells, samples):
    def values(field):
        return np.array([[[float(cells[s,t,y][field]) for s in SOURCES] for t in TAGS] for y in STYLES])
    csd = values("csd_cpu")
    rb = weighted_rank_matrix(csd.reshape(80,24))
    counts = np.array([np.bincount(draw, minlength=24) for draw in samples])
    result = []
    for model, field in MODELS.items():
        x = values(field)
        ra = weighted_rank_matrix(x.reshape(80,24))
        rho = within_rho(ra, rb, np.ones((1,24)))[0]
        reps = np.concatenate([within_rho(ra, rb, counts[i:i+32]) for i in range(0,len(counts),32)])
        lo, hi = np.quantile(reps,[.025,.975])
        result.append(dict(model=model, target="CSD_requested_similarity",
                           pooled_srcc=spearmanr(x.ravel(),csd.ravel())[0],
                           within_style_rate_rho=rho, low=lo, high=hi))
    write("within_style_rate.csv", result)
    y = values(MODELS["R03_target"])
    shortcuts = []
    for label, axes in [("intercept", (0,1)), ("style_only",(1,)), ("rate_tag_only",(0,)),
                        ("style_and_rate_tag", ())]:
        pred = np.zeros_like(y)
        for i in range(24):
            train_mean = np.delete(y, i, axis=2).mean(axis=2)
            pred[:,:,i] = train_mean.mean(axis=axes,keepdims=True) if axes else train_mean
        shortcuts.append(dict(predictors=label, target="R03_target", leave_out="source",
                              oof_r2=1-np.sum((y-pred)**2)/np.sum((y-y.mean())**2),
                              oof_mae=np.abs(y-pred).mean()))
    write("metadata_shortcuts.csv", shortcuts)


def blind(cells):
    by_hash = {v["image_sha256"]: v for v in cells.values()}
    pairs = read(BLIND)
    assert len({(p["audit_id"],p["pair_id"]) for p in pairs}) == len(pairs) == 60
    rows = []
    for p in pairs:
        a,b = [by_hash[p[k + "_sha256"]] for k in ("A","B")]
        for side,v in (("A",a),("B",b)):
            assert all(v[k] == p[k] for k in ("source","style"))
            assert v["tag"] == p[side + "_tag"] and v["reference_sha256"] == p["reference_sha256"]
            assert float(v["nr_r03_target_style_score"]) == float(p[side + "_nr_r03"])
        for model,key in [*MODELS.items(), ("CSD_target","csd_cpu"), ("higher_bpp","installed_bpp"),
                          ("style_label_only",None)]:
            av,bv = (float(a[key]), float(b[key])) if key else (0.,0.)
            rows.append(dict(audit_id=p["audit_id"], pair_id=p["pair_id"], source=p["source"], style=p["style"],
                             model=model, A=av, B=bv, prediction="A" if av>bv else "B" if bv>av else "tie"))
    write("blind60_predictions.csv", rows)


if __name__ == "__main__":
    cells = bind()
    samples = np.random.default_rng(121002).integers(24,size=(REPS,24))
    retrieval(cells,samples)
    within_and_shortcuts(cells,samples)
    blind(cells)
    receipt = {"cell_count":len(cells),"bootstrap_reps":REPS,"bootstrap_unit":"source","seed":121002,
               "input_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (FULL,EIGHT,BLIND)}}
    (OUT/"receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
