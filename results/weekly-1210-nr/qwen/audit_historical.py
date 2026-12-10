"""Audit historical independent visual receipts and compare same-image ratings."""
from collections import Counter, defaultdict
import csv
from hashlib import file_digest
import json
from pathlib import Path
from statistics import fmean

from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
RESULT = ROOT / "results"
OUT = RESULT / "weekly-1210-nr/qwen"
T1 = RESULT / "week-20261124/T1-跨模型复评"
OMNI = RESULT / "style-modeling-data/dataset/omni"
HUMAN = RESULT / "omni22/nr-rigor-v3/human"
BACKUP = Path("M:/风格建模备份-20261119-1639")
MAIN = {"Vector", "Pop_Art", "LEGO", "Line", "Poly", "Origami", "Oil_Painting", "3D_Chibi", "Rick_Morty", "Ghibli"}


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ordinal(value):
    return {"F": 0., "M": 1., "P": 2.}[value] if value in {"F", "M", "P"} else float(value)


def stat(rows, left, right, scope):
    pairs = [(ordinal(r[left]), ordinal(r[right])) for r in rows if r.get(left) and r.get(right)]
    x, y = zip(*pairs)
    rho = float(spearmanr(x, y).statistic) if len(set(x)) > 1 and len(set(y)) > 1 else ""
    return dict(scope=scope, predictor=left, target=right, n=len(pairs), spearman=rho,
                mean_predictor=fmean(x), mean_target=fmean(y))


def verify_qwen(historical):
    qwen = T1 / "qwen"
    rows = read(qwen / "ratings.csv")
    long = {(r["task_id"], r["label"], r["metric"]): r for r in rows}
    assert len(long) == len(rows) == 4192
    responses = set()
    for path in (qwen / "answers").glob("*.json"):
        answer = load(path)
        raw = qwen / "responses" / Path(answer["response_file"]).name
        assert digest(raw) == answer["response_sha256"]
        assert answer["returned_model"] == "qwen3.8-flash"
        responses.add(answer["task_id"])
        for row in answer["rows"]:
            for metric in ("style", "content"):
                match = long[answer["task_id"], row["label"], metric]
                assert match["score_source"] == "model_visual_api" and match["status"] == "rated"
                assert ordinal(match["rating"]) == ordinal(row[metric])
    assert len(responses) == 694
    for row in historical:
        for metric in ("style", "content"):
            match = long[row["task"], row["label"], metric]
            assert row["image_sha256"] == match["image_sha256"]
            assert ordinal(row[f"qwen_{metric}"]) == ordinal(match["rating"])
    return len(responses)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = T1 / "逐图三评者.csv"
    data = read(frozen)
    committed = verify_qwen(data)
    omni = read(OMNI / "image-index.csv")
    human_eval = load(HUMAN / "active-evaluation.json")
    human = HUMAN / "analyses" / human_eval["analysis_id"] / "first-human-scores.csv"
    human_by_image = {r["sha256"]: r for r in read(human)}
    nr_path = RESULT / "omni22/new-ten-20261121/nr/shared-image-predictions.csv"
    nr = {(r["sha256"], r["style_id"]): r for r in read(nr_path)}
    hashes = {r["image_sha256"] for r in data}
    coverage = []
    for split in ("train", "dev", "selection", "test"):
        subset = {r["target_sha256"] for r in omni if r["training_split"] == split}
        coverage.append(dict(target=f"Omni {split}", target_unique_images=len(subset),
                             qwen_overlap=len(hashes & subset)))
    coverage.extend([dict(target="Legacy ten-style NR shared images", target_unique_images=len({key[0] for key in nr}),
                          qwen_overlap=len(hashes & {key[0] for key in nr})),
                     dict(target="Active two-human technical quality panel", target_unique_images=len(human_by_image),
                          qwen_overlap=len(hashes & set(human_by_image)))])
    workbench = RESULT / "omni22/local-workbench-v1"
    gpt_csv = workbench / "quality-ratings-gpt61.csv"
    tasks = {row["task_id"]:row["sha256"] for row in load(workbench/"tasks.json")}
    gpt_hashes = {tasks[row["task_id"]] for row in read(gpt_csv)}
    gpt_receipt = load(workbench/"quality-rating-receipt.json")
    coverage.append(dict(target="GPT-6.1 independent technical-quality review", target_unique_images=len(gpt_hashes),
                         qwen_overlap=len(hashes & gpt_hashes)))
    write(OUT / "historical-overlap.csv", coverage)

    summary = []
    for cohort in sorted({r["cohort"] for r in data}):
        subset = [r for r in data if r["cohort"] == cohort]
        for metric in ("style", "content"):
            for judge in ("gpt", "gemini", "gpt_independent"):
                right = f"{judge}_{metric}"
                if any(r[right] for r in subset):
                    summary.append(stat(subset, f"qwen_{metric}", right, cohort))
    # Exact SHA and intended style. Repeated judgments remain separate in the historical
    # tables but are averaged before joining once to an image-level target.
    groups = defaultdict(list)
    for row in data:
        groups[row["image_sha256"], row["style"]].append(row)
    same_items = []
    for key, observations in groups.items():
        match = nr.get(key)
        if not match:
            continue
        same_items.append(dict(image_sha256=key[0], style=key[1], nr_split=match["split"],
                               n_historical_judgments=len(observations), legacy_nr=float(match["prediction"]),
                               **{metric: fmean(float(r[metric]) for r in observations)
                                  for metric in ("qwen_style", "gpt_style", "gemini_style")}))
    write(OUT / "historical-exact-nr.csv", same_items)
    for split in sorted({r["nr_split"] for r in same_items}):
        panel = [r for r in same_items if r["nr_split"] == split]
        for right in ("gpt_style", "gemini_style"):
            for left in ("legacy_nr", "qwen_style"):
                summary.append(stat(panel, left, right, f"legacy NR exact-hash/style {split}"))
    human_items = []
    for sha, item in human_by_image.items():
        key = sha, item["style"]
        if key not in groups:
            continue
        grouped = groups[key]
        human_items.append(dict(image_sha256=sha, source=item["source"], style=item["style"],
                                human_technical=float(item["human_mean"]),
                                **{metric:fmean(ordinal(r[metric]) for r in grouped)
                                   for metric in ("qwen_style","qwen_content","gpt_style","gpt_content")}))
    write(OUT / "historical-human-overlap.csv", human_items)
    for left in ("qwen_style","qwen_content","gpt_style","gpt_content"):
        summary.append(stat(human_items,left,"human_technical","human technical construct mismatch"))
    write(OUT / "historical-associations.csv", summary)
    receipt = dict(historical_rows=len(data), qwen_verified_answers=committed, qwen_unique_hashes=len(hashes),
                   main_r03_styles=sorted(MAIN),
                   historical_ten_panel_styles=sorted({r["style"] for r in data if r["cohort"]=="ten_panel"}),
                   historical_ten_panel_main_overlap=sorted(MAIN & {r["style"] for r in data if r["cohort"]=="ten_panel"}),
                   historical_cohorts=dict(Counter(r["cohort"] for r in data)),
                   independently_rejudged_gpt_rows=sum(bool(r["gpt_independent_style"]) for r in data),
                   true_human_same_style_rows=len(human_items),
                   inputs_sha256={str(path.relative_to(ROOT)):digest(path) for path in
                                  (frozen,OMNI/"image-index.csv",human,nr_path,T1/"qwen/ratings.csv")})
    backup_roots = ((nr_path,"增量-十类训练-20261121"),(gpt_csv,"增量-发送端风格与内容-20261120"))
    receipt["backup_verification"] = {
        path.name:dict(workspace_sha256=digest(path),
                       backup_sha256=digest(backup) if backup.is_file() else None)
        for path, folder in backup_roots
        for backup in (BACKUP/folder/"项目"/path.relative_to(ROOT),)
    }
    test_hashes = {r["target_sha256"] for r in omni if r["training_split"]=="test"}
    receipt["gpt_technical_archive"] = dict(reviewer=gpt_receipt["reviewer"],reviewer_type=gpt_receipt["reviewer_type"],
                                            unique_images=len(gpt_hashes),omni_test_overlap=len(test_hashes & gpt_hashes))
    (OUT / "historical-receipt.json").write_text(json.dumps(receipt,indent=2) + "\n",encoding="utf-8")


if __name__ == "__main__":
    main()
