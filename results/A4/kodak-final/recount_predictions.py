"""Recount frozen validation outcomes from CSV scores without the model or report engine."""
import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from itertools import combinations, permutations
import json
from pathlib import Path


def digest(path):
    with path.open("rb") as file:
        h = hashlib.sha256()
        for chunk in iter(lambda: file.read(1 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file, strict=True))


AXES = {"nr_r03": "nr_r03_prediction_", "fr_r03_style": "fr_r03_style_prediction_",
        "fr_r03_joint": "fr_r03_joint_prediction_", "fr_r03_content": "fr_r03_content_prediction"}


def score(row, axis, style=None):
    prefix = AXES[axis]
    return float(row[prefix + (style or row["style"])] if prefix.endswith("_") else row[prefix])


def tally(counter, left, right):
    counter["n"] += 1
    counter["wins"] += int(left > right)
    counter["ties"] += int(left == right)


def check(counts, record, half_ties=False):
    expected = (counts["wins"] + (.5 * counts["ties"] if half_ties else 0)) / counts["n"]
    if (record["strict_wins"] != counts["wins"] or record["score_ties"] != counts["ties"]
            or abs(expected - record["estimate"]) > 1e-10):
        raise ValueError("Published and recounted outcomes differ")


def recount(run, history):
    rpt = json.loads((run / "kodak_report.json").read_bytes())
    att = json.loads((run / "inference_receipt.json").read_bytes())
    for name in ("kodak_conditions.csv", "kodak_intact.csv"):
        if digest(run / name) != att["outputs_sha256"][name]:
            raise ValueError(name)
    if digest(run / "inference_receipt.json") != rpt["inference_receipt_sha256"]:
        raise ValueError("Inference receipt differs")
    rows = load_csv(run / "kodak_conditions.csv")
    by_condition = {(r["id"], r["condition"]): r for r in rows}
    original = load_csv(run / "kodak_intact.csv")
    histories = {r["id"]: r for r in load_csv(history)}
    if len(rows) != len(by_condition) or len(rows) != 7680 or len(original) != len(histories) or len(original) != 1920:
        raise ValueError("Incomplete image roster")
    rates = defaultdict(list)
    styles = defaultdict(list)
    controls = {k: {axis: Counter() for axis in AXES} for k in ("mismatched", "crop80", "crop50")}
    penalties = {kind: Counter() for kind in ("intact", *controls)}
    changes = {kind: Counter() for kind in controls}
    for r in original:
        hist = histories[r["id"]]
        if any(r[k] != hist[k] for k in ("image_sha256", "reference_sha256", "source", "style", "tag")):
            raise ValueError(r["id"])
        if r != by_condition[r["id"], "intact"]:
            raise ValueError("Intact CSVs disagree")
        rates[r["source"], r["style"]].append((r, float(hist["dinov2"])))
        styles[r["source"], r["tag"]].append(r)
        for kind, ctr in penalties.items():
            row = by_condition[r["id"], kind]
            penalty = score(row, "fr_r03_style") - score(row, "fr_r03_joint")
            if penalty < -1e-6:
                raise ValueError("Unexpected target score increase under the content penalty")
            ctr["rows"] += 1
            ctr["lowered_by_more_than_1e-6"] += int(penalty > 1e-6)
            ctr["sum_score_reduction"] += penalty
        for kind, ctr in controls.items():
            contrast = by_condition[r["id"], kind]
            for axis in AXES:
                tally(ctr[axis], score(r, axis), score(contrast, axis))
            style_win = score(r, "fr_r03_style") > score(contrast, "fr_r03_style")
            joint_win = score(r, "fr_r03_joint") > score(contrast, "fr_r03_joint")
            changes[kind]["gained_strict_win"] += int(joint_win and not style_win)
            changes[kind]["lost_strict_win"] += int(style_win and not joint_win)
    for kind, arr in controls.items():
        for axis, ctr in arr.items():
            check(ctr, rpt["condition_comparisons"][kind]["target_head_and_content"]["metrics"][axis])
    rate_counts = {axis: Counter() for axis in AXES}
    for group in rates.values():
        if len(group) != 8:
            raise ValueError("Incomplete same-style rate group")
        for (a, da), (b, db) in combinations(sorted(group, key=lambda item: item[0]["tag"]), 2):
            if da == db:
                continue
            preferred, other = (a, b) if da > db else (b, a)
            for axis, ctr in rate_counts.items():
                tally(ctr, score(preferred, axis), score(other, axis))
    for axis, ctr in rate_counts.items():
        check(ctr, rpt["rate_comparisons"]["archived_dino_cls"]["metrics"][axis])
    style_counts = {axis: Counter() for axis in AXES if axis != "fr_r03_content"}
    for group in styles.values():
        if len(group) != 10:
            raise ValueError("Incomplete same-rate style group")
        for target, other in permutations(group, 2):
            for axis, ctr in style_counts.items():
                tally(ctr, score(target, axis), score(other, axis, target["style"]))
    for axis, ctr in style_counts.items():
        check(ctr, rpt["style_selectivity"]["metrics"][axis], half_ties=True)
    return dict(freeze_sha256=rpt["freeze_sha256"], inference_receipt_sha256=rpt["inference_receipt_sha256"],
                historical_metrics_sha256=digest(history), condition_rows=len(rows),
                condition_comparisons=controls, same_style_dino_pair_counts=rate_counts,
                target_style_selectivity_counts=style_counts, target_score_penalties=penalties,
                target_style_to_joint_strict_win_changes=changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    args = parser.parse_args()
    result = recount(args.run, args.history)
    (args.run / "score_recount.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("Verified three interventions, within-style rate rankings and across-style preference scores.")
