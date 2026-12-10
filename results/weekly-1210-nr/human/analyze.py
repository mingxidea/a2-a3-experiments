"""Analyze human returns without combining fixture rows, style grades, or technical quality."""
import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import fmean
import sys

from build_omni import BASE, ROOT, read

sys.path.insert(0, str(ROOT / "work/kodak-nr/liqe/vendor"))
import numpy as np
from scipy.stats import kendalltau, pearsonr, spearmanr


def correlations(a, b):
    nil = {"SRCC": None, "PLCC": None, "KRCC": None, "n": len(a)}
    if len(a) < 3 or len(set(a)) < 2 or len(set(b)) < 2:
        return nil
    for key, fn in zip(("SRCC", "PLCC", "KRCC"), (spearmanr, pearsonr, kendalltau)):
        value = float(fn(a, b).statistic)
        nil[key] = value if math.isfinite(value) else None
    return nil


def cohen(a, b, labels, ordinal=False):
    if not a:
        return None
    rows, cols = Counter(a), Counter(b)
    weight = lambda x, y: ((x-y)/(len(labels)-1))**2 if ordinal else float(x != y)
    observed = fmean(weight(x, y) for x, y in zip(a, b))
    expected = sum(weight(x,y)*rows[x]*cols[y] for x,y in itertools.product(labels, repeat=2))/len(a)**2
    return 1-observed/expected if expected else None


def fleiss(votes, participants, categories):
    groups = [Counter(votes[p].values()) for p in votes if set(votes[p]) == participants]
    n = len(participants)
    if n < 2 or not groups:
        return {"pairs": 0, "kappa": None}
    agreement = fmean(sum(v*(v-1) for v in counts.values())/(n*(n-1)) for counts in groups)
    chance = sum((sum(c[k] for c in groups)/(n*len(groups)))**2 for k in categories)
    return {"pairs": len(groups), "kappa": (agreement-chance)/(1-chance) if chance < 1 else None}


def icc_average_absolute(matrix):
    """Two-way random, absolute agreement for the mean of k raters, complete items."""
    array = np.asarray(matrix, dtype=float)
    if array.ndim != 2 or min(array.shape) < 2:
        return None
    n, k = array.shape
    grand = array.mean()
    row, col = array.mean(axis=1), array.mean(axis=0)
    ms_row = k*np.square(row-grand).sum()/(n-1)
    ms_col = n*np.square(col-grand).sum()/(k-1)
    ms_error = np.square(array-row[:,None]-col[None,:]+grand).sum()/((n-1)*(k-1))
    denom = ms_row+(ms_col-ms_error)/n
    return float((ms_row-ms_error)/denom) if denom else None


def ingest(key, paths, omni, fixture, axis):
    by_pair = {r["pair_id"]: r for r in key}
    expected = key[0]["audit_id"]
    answers = {}
    for path in paths:
        for row in read(path):
            who, pair = (row[k] for k in ("participant_id", "pair_id"))
            choice = row["style_choice" if axis == "target_style_matching" else "choice"]
            is_fixture = who.lower().startswith(("fixture", "test", "synthetic")) or row.get("mode") == "fixture"
            if is_fixture != fixture or (omni and row.get("mode") != ("fixture" if fixture else "participant")):
                raise ValueError(f"Fixture and human inputs must stay separate: {path}")
            if row["audit_id"] != expected or pair not in by_pair or not who.strip():
                raise ValueError(f"Wrong study or unknown participant/pair: {path}")
            if choice not in (("A","B") if omni else ("A","B","tie")):
                raise ValueError(f"Invalid choice: {path}")
            suffix = "preference" if axis == "personal_liking" else "score"
            grades = tuple(int(row[f"{side}_{suffix}"]) for side in ("A","B")) if omni else ()
            if not all(1 <= score <= 5 for score in grades):
                raise ValueError(f"Out of range preference score: {path}")
            if answers.setdefault((who,pair),(choice,grades)) != (choice,grades):
                raise ValueError(f"Conflicting duplicate participant–pair: {path}")
    return answers


def run(key, predictions, paths, omni, fixture=False, axis="legacy"):
    answers = ingest(key, paths, omni, fixture, axis)
    pairs = {r["pair_id"]: r for r in key}
    raters = sorted({who for who, _ in answers})
    first = {pair:r for pair,r in pairs.items() if not r.get("repeat_of")}
    votes = defaultdict(dict)
    same_item = defaultdict(list)
    repeat = defaultdict(list)
    for (who,pair),(choice,grades) in answers.items():
        details = pairs[pair]
        if pair in first:
            votes[pair][who] = choice
            if omni:
                for index, side in enumerate(("A","B")):
                    same_item[details["style"], details[f"{side}_id"], who].append(grades[index])
        elif (who,details["repeat_of"]) in answers:
            old_choice, old_grades = answers[who,details["repeat_of"]]
            repeat[who].append((choice != old_choice, old_grades, grades[::-1]))
    by_model=defaultdict(dict)
    model_status=defaultdict(dict)
    image_values=defaultdict(dict)
    for r in predictions:
        if r.get("provenance") == "software_fixture" and not fixture:
            raise ValueError("Fixture predictions cannot be used for human analysis")
        if r["pair_id"] not in pairs:
            raise ValueError("Model prediction contains an unknown pair or side")
        p = r["pair_id"]
        if any(r[k] != pairs[p][k] for k in ("audit_id","source","style","A_sha256","B_sha256")
               if k in r and k in pairs[p]):
            raise ValueError(f"Prediction is tied to a different audit key: {p}")
        model = r["model"]
        if p in model_status[model]:
            raise ValueError("Duplicate model–pair")
        status = r.get("status","ok")
        if status not in {"ok","missing","invalid","unparsed"}:
            raise ValueError(f"Unknown model score status at {p}")
        model_status[model][p] = status
        point = []
        for side in ("A","B"):
            value = r.get(side)
            side_status = r.get(f"{side}_status",status)
            if side_status not in {"ok","missing","invalid","unparsed"}:
                raise ValueError(f"Unknown image score status: {p}/{side}")
            if value and side_status == "ok":
                parsed = float(value)
                if not math.isfinite(parsed):
                    raise ValueError(f"Nonfinite image score: {p}/{side}")
                point.append(parsed)
            else:
                point.append(None)
        image_values[model][p] = point
        if status != "ok":
            if r["prediction"]:
                raise ValueError(f"Missing/invalid model score must not declare a direction: {p}")
            continue
        if r["prediction"] not in {"A","B","tie"}:
            raise ValueError(f"Model prediction must name A, B, or a true tie: {p}")
        values = point
        if values[0] is not None:
            a,b = values
            if not all(math.isfinite(k) for k in values) or r["prediction"] != ("A" if a>b else "B" if a<b else "tie"):
                raise ValueError(f"Prediction scores and direction differ: {p}")
        by_model[model][p] = (*values,r["prediction"])
    aud = {}
    for model, statuses in model_status.items():
        table = by_model[model]
        if set(statuses) != set(pairs):
            raise ValueError(f"Incomplete predictions: {model}")
        primary = [(p,c) for p,d in votes.items() for c in d.values() if c!="tie"]
        comparable = [(p,c) for p,c in primary if p in table and table[p][2]!="tie"]
        independent = []
        for p, by_person in votes.items():
            counts = Counter(by_person.values())
            if p in table and counts["A"] != counts["B"] and table[p][2]!="tie":
                independent.append(("A" if counts["A"]>counts["B"] else "B") == table[p][2])
        result = dict(decisive_human_votes=len(primary), comparable_votes=len(comparable),
                      primary_pair_model_status=dict(Counter(statuses[p] for p in first)),
                      decisive_votes_without_valid_model_score=sum(p not in table for p,c in primary),
                      decisive_votes_with_model_tie=sum(p in table and table[p][2]=="tie" for p,c in primary),
                      agreement=fmean(table[p][2]==c for p,c in comparable) if comparable else None,
                      majority_pairs=len(independent), majority_agreement=fmean(independent) if independent else None)
        group_key = "stratum" if omni else "transition"
        result["by_design_group"] = {}
        for group in sorted({r[group_key] for r in first.values()}):
            group_votes = [(p,c) for p,c in comparable if first[p][group_key] == group]
            result["by_design_group"][group] = {
                "n":len(group_votes),
                "agreement":fmean(table[p][2]==c for p,c in group_votes) if group_votes else None,
            }
        if omni:
            score = defaultdict(list)
            for pair,r in first.items():
                for side,p in zip(("A","B"),image_values[model][pair]):
                    if p is not None:
                        score[r["style"],r[f"{side}_id"]].append(p)
            corrs = {}
            for style in sorted({r["style"] for r in first.values()}):
                x,y=[],[]
                for (requested,image), values in score.items():
                    per_person = [fmean(same_item[requested,image,w]) for w in raters if same_item[requested,image,w]]
                    if requested == style and per_person:
                        x.append(fmean(values)); y.append(fmean(per_person))
                corrs[style] = correlations(x,y)
            name = "omni_personal_preference_grade" if axis == "personal_liking" else "omni_style_grade"
            result[name + "_by_prompt"] = corrs
            result[name + "_macro"] = {
                m: fmean(v[m] for v in corrs.values() if v[m] is not None)
                if any(v[m] is not None for v in corrs.values()) else None for m in ("SRCC","PLCC","KRCC")}
        else:
            x,y=[],[]
            for p, by_person in votes.items():
                if p not in table:
                    continue
                a,b,_ = table[p]
                if a is not None:
                    x.append(b-a); y.append(fmean({"B":1,"tie":0,"A":-1}[v] for v in by_person.values()))
            result["kodak_pair_margin_vs_mean_vote"] = correlations(x,y)
        aud[model] = result
    kappa = []
    for a,b in itertools.combinations(raters,2):
        common = [d for d in votes.values() if a in d and b in d]
        kappa.append(dict(raters=[a,b], n=len(common), cohen_kappa=cohen([d[a] for d in common],
                          [d[b] for d in common], ("A","B") if omni else ("A","B","tie"))))
    agreement = dict(pairwise=kappa, fleiss=fleiss(votes,set(raters),("A","B") if omni else ("A","B","tie")))
    if omni:
        items = sorted({(style,i) for (style,i,w),vals in same_item.items() if vals})
        complete = [[fmean(same_item[style,i,w]) for w in raters] for style,i in items
                    if all(same_item[style,i,w] for w in raters)]
        name = "personal_preference_grade" if axis == "personal_liking" else "style_grade"
        agreement[name + "_ICC_2_k_absolute"] = {"complete_images_by_style": len(complete),
                                                 "icc": icc_average_absolute(complete)}
    repeats = {}
    for who, rows in repeat.items():
        a,b = (list(itertools.chain.from_iterable(r[k] for r in rows)) for k in (1,2))
        repeats[who] = dict(n=len(rows), reversed_side_choice_consistency=fmean(r[0] for r in rows),
                            score_same=fmean(x==y for x,y in zip(a,b)),
                            score_quadratic_weighted_kappa=cohen(a,b,tuple(range(1,6)),ordinal=True))
    return dict(study=key[0]["audit_id"], input_class="software_fixture" if fixture else "submitted_as_human",
                primary_votes=sum(map(len,votes.values())), total_responses=len(answers), participants=len(raters),
                model_results=aud, interrater=agreement, within_rater_hidden_retest=repeats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("omni","kodak"))
    parser.add_argument("returns", nargs="+", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--supplement", action="append", type=Path,
                        help="Override automatic discovery of panel-specific official Qwen supplements")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixture", action="store_true")
    args = parser.parse_args()
    if args.fixture and "fixture" not in args.output.stem.lower():
        parser.error("Fixture outputs must contain 'fixture' in their filename")
    omni = args.panel == "omni"
    version = "v1"
    if omni:
        ids = {row["audit_id"] for path in args.returns for row in read(path)}
        v2_lock = BASE / "omni-v2-panel-receipt.json"
        v2 = json.loads(v2_lock.read_bytes()) if v2_lock.is_file() else None
        if v2 and v2["audit_id"] in ids:
            if ids != {v2["audit_id"]}:
                parser.error("Analyze legacy and v2 questionnaires separately")
            version = "v2"
    key = (BASE / "omni_pairs_private.csv" if omni else
           ROOT / "results/A5/human-rate-audit/human_rate_audit_pairs_key.csv")
    if omni and version == "v2":
        key = BASE / "omni_v2_pairs_private.csv"
    scores = args.predictions or (BASE / "omni_predictions.csv" if omni else
                                  BASE.parent / "kodak/blind60_predictions.csv")
    if omni:
        name = "omni-v2-panel-receipt.json" if version == "v2" else "omni-panel-receipt.json"
        lock = json.loads((BASE / name).read_bytes())
        if hashlib.sha256(key.read_bytes()).hexdigest() != lock["private_key_sha256"]:
            raise ValueError("Omni private key changed")
        if not args.predictions and hashlib.sha256(scores.read_bytes()).hexdigest() != lock["models_sha256"]:
            raise ValueError("Omni frozen predictions changed")
    supplement_prefix = "omni_v2" if omni and version == "v2" else args.panel
    supplement = args.supplement if args.supplement is not None else (
        [] if args.fixture else sorted(BASE.glob(f"{supplement_prefix}_qwen_*_supplement.csv")))
    predictions = [row for path in (scores, *supplement) for row in read(path)]
    key_rows = read(key)
    if omni and version == "v2":
        result = dict(study=lock["audit_id"], protocol_version=lock["version"], axes={
            name:run(key_rows,predictions,args.returns,True,args.fixture,axis=name)
            for name in ("personal_liking","target_style_matching")})
    else:
        result = run(key_rows, predictions, args.returns, omni, args.fixture)
    result["prediction_sha256"] = {path.name:hashlib.sha256(path.read_bytes()).hexdigest()
                                   for path in (scores,*supplement)}
    result["input_sha256"] = {path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in args.returns}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
