"""Descriptive correlations on the legacy one-person, floor-limited panel."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, pearsonr, spearmanr

OUT = Path(__file__).resolve().parent


def stats(rows, field):
    eligible = [r for r in rows if r.get(field) is not None]
    x = np.array([float(r[field]) for r in eligible])
    y = np.array([float(r["human"]) for r in eligible])
    base = dict(model=field,n=len(y),distinct_human_scores=len(set(y)))
    if len(set(x))<2 or len(set(y))<2:
        return dict(base,srcc=None,plcc=None,krcc=None)
    return dict(base,srcc=float(spearmanr(x,y)[0]),plcc=float(pearsonr(x,y)[0]),
                krcc=float(kendalltau(x,y)[0]))


def main():
    with (OUT/"legacy-style-r03.csv").open(encoding="utf-8",newline="") as f:
        data = list(csv.DictReader(f))
    qwenpath = OUT.parent/"qwen/official-human-dev40.jsonl"
    models = ["r03","teacher","legacy_topiq"]
    if qwenpath.is_file():
        qwen = [json.loads(line) for line in qwenpath.read_text(encoding="utf-8").splitlines()]
        lookup = {(r["image_sha256"],r["style"]):r["rating"] for r in qwen}
        assert len(qwen)==len(lookup)==len(data) and set(lookup)=={(r["sha256"],r["style"]) for r in data}
        for r in data:
            r["qwen"] = lookup[(r["sha256"],r["style"])]
            assert r["qwen"] is None or type(r["qwen"]) is int and 1<=r["qwen"]<=10
        models.append("qwen")
    rows = []
    for style in ["all",*sorted({r["style"] for r in data})]:
        selected = [r for r in data if r["style"]==style or style=="all"]
        for field in models:
            rows.append(dict(style=style,**stats(selected,field)))
    with (OUT/"legacy-style-correlations.csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Inspect the only two non-floor votes against the lower-rated images for that same target.
    ranks = []
    for r in data:
        if float(r["human"])==1:
            continue
        floor = [s for s in data if s["style"]==r["style"] and float(s["human"])==1]
        for field in models:
            scores = [float(s[field]) for s in floor if s.get(field) is not None]
            point = r.get(field)
            value = None if point is None else float(point)
            ranks.append(dict(task=r["task_id"],style=r["style"],human=r["human"],model=field,
                              predicted=value,lower_rated_peers=len(scores),
                              beats=None if value is None else sum(value>s for s in scores),
                              ties=None if value is None else sum(value==s for s in scores)))
    with (OUT/"legacy-style-nonfloor.csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(ranks[0]))
        writer.writeheader()
        writer.writerows(ranks)


if __name__=="__main__":
    main()
