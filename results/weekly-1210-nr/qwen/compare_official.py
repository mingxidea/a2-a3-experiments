"""Compare aligned independent Qwen predictions, R03 and frozen Omni labels."""
import argparse
from collections import Counter
import csv
from hashlib import file_digest
import json
from pathlib import Path
from statistics import fmean
from math import isfinite

import numpy as np
from scipy.stats import kendalltau, pearsonr, rankdata, spearmanr

from run_official import OUT, ROOT, STYLES, kodak_manifest, manifest

OMNI = ROOT / "results/weekly-1210-nr/omni/per-image-predictions.csv"


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def correlation(left, right, method):
    if len(set(left)) < 2 or len(set(right)) < 2:
        return None
    result = float(method(left, right).statistic)
    return result if isfinite(result) else None


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def hash_path(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def paired_bootstrap(aligned, draws=5000):
    by_style = {style: [row for row in aligned if row["style"] == style] for style in STYLES}
    groups = np.array([row["group"] for row in by_style[STYLES[0]]])
    blocks = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    predictors = ("qwen", "official_nr", "r03", "label")
    frame = [np.array([[r[key] for r in by_style[style]] for style in STYLES]).T for key in predictors]
    contrasts = ((0, 1), (2, 0))

    def measure(indices):
        arrays = [rankdata(values[indices], axis=0) for values in frame]
        centered = [values - values.mean(axis=0) for values in arrays]
        truth = centered[-1]
        correlations = []
        for guess in centered[:-1]:
            norm = np.sqrt((guess**2).sum(axis=0) * (truth**2).sum(axis=0))
            values = np.divide((guess*truth).sum(axis=0), norm, out=np.full(len(STYLES), np.nan), where=norm > 0)
            correlations.append(values)
        differences = [correlations[left]-correlations[right] for left,right in contrasts]
        return [np.nanmean(values) if np.isfinite(values).any() else np.nan for values in differences]

    point = measure(np.arange(len(groups)))
    rng = np.random.default_rng(20261210)
    boot = np.array([measure(np.concatenate([blocks[index] for index in rng.integers(len(blocks),size=len(blocks))]))
                     for _ in range(draws)])
    return [dict(contrast=f"{predictors[left]}_minus_{predictors[right]}",n_images=len(groups),
                 n_source_groups=len(blocks),point=point[index],ci95_low=np.nanquantile(boot[:,index],.025),
                 ci95_high=np.nanquantile(boot[:,index],.975),draws=draws,
                 finite_draws=int(np.isfinite(boot[:,index]).sum()))
            for index,(left,right) in enumerate(contrasts)]


def compare_kodak(path, omni_runtime):
    records = load_jsonl(path)
    if any(row["runtime"] != omni_runtime or row["variant"] != "original_order" for row in records):
        raise ValueError("Kodak and Omni inference settings must match")
    indexed = {row["image_sha256"]: row["ratings"] for row in records}
    expected = {row["target_sha256"] for row in kodak_manifest()}
    if len(indexed) != len(records) or set(indexed) != expected:
        raise ValueError("Expected one prediction per distinct frozen Kodak input")
    keys = ROOT / "results/A5/human-rate-audit/human_rate_audit_pairs_key.csv"
    with keys.open(encoding="utf-8-sig", newline="") as file:
        pairs = list(csv.DictReader(file))
    paired = []
    for row in pairs:
        scores = [indexed[row[side+"_sha256"]] for side in ("A","B")]
        a, b = [score[row["style"]] if score is not None else None for score in scores]
        opinion = "unparsed" if a is None or b is None else "A" if a > b else "B" if b > a else "tie"
        rate = "A" if float(row["A_bpp"]) > float(row["B_bpp"]) else "B"
        matrix = "A" if float(row["A_nr_r03"]) > float(row["B_nr_r03"]) else (
                 "B" if float(row["B_nr_r03"]) > float(row["A_nr_r03"]) else "tie")
        outcome = opinion if opinion in ("unparsed", "tie") else (
            "higher_rate_wins" if opinion == rate else "lower_rate_wins")
        paired.append(dict(pair_id=row["pair_id"],source=row["source"],style=row["style"],
                           A_sha256=row["A_sha256"],B_sha256=row["B_sha256"],
                           A_bpp=row["A_bpp"],B_bpp=row["B_bpp"],A_qwen=a,B_qwen=b,
                           qwen_winner=opinion,r03_winner=matrix,higher_rate=rate,
                           rate_preference=outcome))
    write_csv(OUT / "official-kodak-pair-preferences.csv", paired)
    receipt = dict(distinct_images=len(indexed), pairs=len(pairs),
                   qwen_outcomes=dict(Counter(row["qwen_winner"] for row in paired)),
                   rate_preference=dict(Counter(row["rate_preference"] for row in paired)),
                   full_agreement_with_r03=sum(row["qwen_winner"]==row["r03_winner"] for row in paired),
                   human_ballots_used=0, pair_key_sha256=hash_path(keys), qwen_sha256=hash_path(path))
    (OUT / "official-kodak-receipt.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--omni-only", action="store_true", help="Analyze completed Omni scores while Kodak runs")
    args = parser.parse_args()
    official = OUT / "official-qwen3-vl-2b.jsonl"
    records = load_jsonl(official)
    official_hash = "7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0"
    if any(row["runtime"] != records[0]["runtime"] or row["runtime"]["weights_sha256"] != official_hash
           for row in records):
        raise ValueError("Official weights or inference runtime drift")
    indexed = {(row["image_sha256"], row["variant"]): row for row in records}
    if len(indexed) != len(records):
        raise ValueError("Duplicate official prediction")
    with OMNI.open(encoding="utf-8-sig", newline="") as file:
        comparison = {row["image_sha256"]: row for row in csv.DictReader(file)}
    expected = {row["target_sha256"] for row in manifest()}
    if set(comparison) != expected or any(key[0] not in expected for key in indexed):
        raise ValueError("Control and prediction manifest hashes must match the frozen 333")
    primary = {sha: row for (sha, variant), row in indexed.items()
               if variant == "original_order" and row["ratings"] is not None}
    invalid = [(sha, variant) for (sha, variant), row in indexed.items() if row["ratings"] is None]
    aligned = []
    for sha, qwen in primary.items():
        row = comparison[sha]
        if qwen["id"] != row["id"]:
            raise ValueError(f"Image identity conflict: {sha}")
        for style in STYLES:
            score = float(qwen["ratings"][style])
            aligned.append(dict(id=row["id"],image_sha256=sha,group=row["group"],
                                author_style=row["author_style"],style=style,qwen=score,
                                label=float(row[f"label_{style}"]),
                                r03=float(row[f"r03_{style}"]),
                                legacy_nr=float(row[f"a3_style_nr_{style}"]),
                                official_nr=float(row["official_nr"])))
    write_csv(OUT / "official-paired-long.csv", aligned)
    stats = []
    comparisons = (("qwen","label"),("r03","label"),("legacy_nr","label"),("official_nr","label"),
                   ("r03","qwen"),("legacy_nr","qwen"),("official_nr","qwen"))
    for style in STYLES:
        selected = [row for row in aligned if row["style"]==style]
        for left, right in comparisons:
            x = [row[left] for row in selected]
            y = [row[right] for row in selected]
            stats.append(dict(style=style,predictor=left,target=right,n=len(selected),
                              srcc=correlation(x,y,spearmanr),plcc=correlation(x,y,pearsonr),
                              krcc=correlation(x,y,kendalltau),
                              unique_predictor_values=len(set(x))))
    write_csv(OUT / "official-per-style.csv", stats)
    macro = []
    for left, right in comparisons:
        values = [row for row in stats if row["predictor"]==left and row["target"]==right]
        macro.append(dict(predictor=left,target=right,
                          mean_srcc=fmean(row["srcc"] for row in values if row["srcc"] is not None),
                          mean_plcc=fmean(row["plcc"] for row in values if row["plcc"] is not None),
                          mean_krcc=fmean(row["krcc"] for row in values if row["krcc"] is not None),
                          defined_styles=sum(row["srcc"] is not None for row in values)))
    write_csv(OUT / "official-macro.csv", macro)
    write_csv(OUT / "official-macro-paired-bootstrap.csv", paired_bootstrap(aligned))
    controls = []
    for (sha, variant), row in indexed.items():
        if variant != "reverse_order" or sha not in primary or row["ratings"] is None:
            continue
        baseline = primary[sha]["ratings"]
        reverse = row["ratings"]
        for style in STYLES:
            controls.append(dict(image_sha256=sha,style=style,original=baseline[style],reverse=reverse[style],
                                 absolute_change=abs(reverse[style]-baseline[style])))
    if controls:
        write_csv(OUT / "official-order-control.csv", controls)
    receipt = dict(frozen_images=len(expected),valid_primary_images=len(primary),labels_per_image=len(STYLES),
                   independent_source_groups=len({row["group"] for row in aligned}),
                   invalid_results=invalid, order_control_images=len(controls)//len(STYLES),
                   order_control_mean_absolute_change=fmean(r["absolute_change"] for r in controls) if controls else None,
                   order_control_exact_fraction=fmean(r["absolute_change"]==0 for r in controls) if controls else None,
                   runtime=records[0]["runtime"], score_distribution=dict(Counter(row["qwen"] for row in aligned)),
                   comparison_sha256=hash_path(OMNI), direct_qwen_sha256=hash_path(official))
    (OUT / "official-analysis-receipt.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    kodak = OUT / "official-kodak-blind60.jsonl"
    if kodak.exists() and not args.omni_only:
        compare_kodak(kodak, records[0]["runtime"])


if __name__ == "__main__":
    main()
