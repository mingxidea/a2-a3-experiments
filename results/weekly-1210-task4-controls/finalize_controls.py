"""Close Task 4 from synchronized Qwen images and completed evaluation caches."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from evaluate_controls import METRICS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / "work/weekly-1210-task4-controls"
UPSTREAM = ROOT / "work/weekly-1210-fr/upstream/stage0"
REF = ROOT / "deliverables/Kodak24原照全量报告/media/original"
ASSETS = ROOT / "work/weekly-1210-fr-v2/cloud/task4/indep"
A6 = ROOT / "results/A6/ultralow-under-015/fr-r03-extension/kodak24_12rate_fr_r03_points.csv"
CSD = ROOT / "a6work/kodak24_8rate_full_metrics_r03.csv"
TEXT = ROOT / "work/weekly-1210-fr/download/T2_uniform_relaxed__S0_baseline"
R055 = WORK / "archive/r055-example/out"
R220 = WORK / "archive/out"
NR_WEIGHTS = {
    "topiq_nr": {"9a73138beb3748dd6a83365610ac88fa1cd53225342c77fc9ed44a3be461354c"},
    "liqe": {"404c1a20ccfa75658b01f6a36ae0cc004b0a0ca8f950f5335b9e9f6d9bf186a3",
             "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"},
}


def run(script, *args):
    subprocess.run([sys.executable, "-B", str(HERE / script), *map(str, args)], check=True)


def run_eval(*args):
    run("evaluate_controls.py", "--stage0-code", UPSTREAM, *args)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()



def complete_scores(path):
    data = rows(path)
    ids = {r["id"] for r in data}
    if len(data) != 240 or len(ids) != 240:
        raise ValueError(f"Expected 240 unique scoring rows in {path}")
    for row in data:
        for metric in METRICS:
            if not row.get(metric) or not math.isfinite(float(row[metric])):
                raise ValueError(f"Invalid {metric} for {row['id']} in {path}")
    return {r["id"]: r for r in data}


def compare(primary, secondary, *, same_metrics=False):
    if primary.keys() != secondary.keys():
        raise ValueError("Evaluation IDs differ")
    fields = ("source", "style", "tag", "image_sha256", "reference_sha256")
    for key, row in primary.items():
        if any(row[field] != secondary[key][field] for field in fields):
            raise ValueError(f"Evaluation evidence differs for {key}")
    stats = {}
    for metric in METRICS:
        delta = [float(primary[key][metric]) - float(secondary[key][metric]) for key in primary]
        stats[metric] = dict(max_abs=max(map(abs, delta)),
                             mean_abs=sum(map(abs, delta))/len(delta),
                             mean_signed=sum(delta)/len(delta),
                             changed=sum(d != 0 for d in delta))
    if same_metrics and any(metric["max_abs"] > 1e-12 for metric in stats.values()):
        raise ValueError("Synchronized joined scores differ from independently merged Linux scores")
    return stats


def linux_scores(folder, edition, manifest, table):
    nr = folder / "official_nr_receipt.json"
    neural = folder / "neural.csv"
    fr = folder / "fr.csv"
    joined = folder / f"control4a_{edition}_scores.csv"
    frozen = json.loads(nr.read_bytes())
    workers = frozen.get("workers", {})
    if (
        frozen.get("frozen") is not True or frozen.get("distinct_pids") is not True
        or frozen.get("rows") != 240 or frozen.get("points_sha256") != digest(neural)
        or set(workers) != NR_WEIGHTS.keys()
        or any(worker.get("scored") != 240 or worker.get("missing") != 0
               or set((worker.get("weights_sha256") or {}).values()) != NR_WEIGHTS[name]
               for name, worker in workers.items())
        or len({w.get("pid") for w in workers.values() if isinstance(w.get("pid"), int)}) != 2
    ):
        raise ValueError(f"Invalid official Linux worker receipt: {nr}")
    for path in (neural, fr):
        data = rows(path)
        if len(data) != 240 or len({r["id"] for r in data}) != 240:
            raise ValueError(f"Incomplete Linux inputs: {path}")
        if any(not r.get("image_sha256") or not r.get("reference_sha256") for r in data):
            raise ValueError(f"Expected image/reference SHA-256 per scored row: {path}")
    run_eval("stitch", "--input", manifest, "--fr", fr, "--output", table, "--neural", neural)
    data = complete_scores(table)
    compare(data, complete_scores(joined), same_metrics=True)
    return data, dict(backend="frozen Linux", rows=240, all_metrics=list(METRICS),
                      synchronized_files_sha256={p.name: digest(p) for p in (nr, neural, fr, joined)},
                      independently_joined_sha256=digest(table), official_nr_receipt=frozen)


def revise_text(out, independent):
    readme = (HERE / "README.md").read_text(encoding="utf-8-sig").splitlines()
    linux_line = ("- 错配主表使用 Linux 冻结评测 240 对。Windows 备用表独立保存在 "
                  "control4a_mismatch_windows_scores.csv，逐项差异及规范回执见 mismatch-linux-verification.json。")
    indep_line = ("- 独立对照已完成 240/240 张，纯风格提示、种子、6 B 请求和图像哈希均已核验。"
                  "参见逐图评分 control4a_indep_scores.csv 与视觉对照图 fig_task4_visual_examples.jpg。")
    replacements = {"- 使用 Windows CPU/GPU": linux_line,
                    "- 错配主表使用 Linux": linux_line}
    if independent:
        replacements.update({"- 独立对照已验证": indep_line, "- 独立对照已完成": indep_line, "- 独立对照的 240": indep_line})
    for i, line in enumerate(readme):
        for prefix, updated in replacements.items():
            if line.startswith(prefix):
                readme[i] = updated
                break
    (out / "README.md").write_text(chr(10).join(readme) + chr(10), encoding="utf-8")

    old = (HERE / "verification.log").read_text(encoding="utf-8").splitlines()
    generated = ("Linux mismatch", "Windows mismatch", "Linux independent")
    payload = [s for s in old if not s.startswith(generated)
               and not (independent and s.startswith("Independent control"))]
    payload += ["Linux mismatch 240/240 pairs and 15/15 metrics verified by SHA-256 and independent join.",
                "Windows mismatch 240/240 fallback preserved; per-metric Linux comparisons recorded."]
    if independent:
        payload += ["Linux independent 240/240 receipts and distinct PNGs, 15/15 metrics, 8/8 visual rows."]
    (out / "verification.log").write_text(chr(10).join(payload) + chr(10), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--linux-output", type=Path,
                        help="Override the synchronized Linux evaluation/indep directory")
    parser.add_argument("--linux-mismatch", type=Path, default=ASSETS.parent / "evaluation/mismatch")
    parser.add_argument("--mismatch-only", action="store_true", help="Close the Linux mismatch table first")
    parser.add_argument("--prepare-only", action="store_true", help="Validate and project independent inputs")
    args = parser.parse_args()
    if args.prepare_only and args.mismatch_only:
        parser.error("--mismatch-only and --prepare-only are mutually exclusive")

    stage0_csv = UPSTREAM / "baseline_12rate_fr_full.csv"
    independent = not args.mismatch_only
    manifest = WORK / "indep_inputs.csv"
    if independent:
        sync_manifest = args.assets / "manifest.csv"
        count = len(rows(sync_manifest)) if sync_manifest.is_file() else 0
        if count != 240:
            parser.exit(2, f"Independent synchronized manifest has {count}/240 rows; finalization has not started." + chr(10))
        run_eval("check-indep", "--stage0-csv", stage0_csv, "--style-prompts",
                 ROOT / "results/A2/received/style_prompts.json", "--input", sync_manifest,
                 "--assets", args.assets, "--references", REF, "--output", manifest)
    if args.prepare_only:
        return

    with TemporaryDirectory(prefix=".task4-finalize-", dir=HERE) as temp:
        out = Path(temp)
        run_eval("prepare", "--stage0-csv", stage0_csv, "--references", REF, "--images", R220, "--out", out)
        mismatch = out / "control4a_mismatch_scores.csv"
        data, receipt = linux_scores(args.linux_mismatch, "mismatch", out / "mismatch_inputs.csv", mismatch)
        backup = HERE / "control4a_mismatch_windows_scores.csv"
        if not backup.exists():
            backup = HERE / "control4a_mismatch_scores.csv"
            shutil.copyfile(backup, out / "control4a_mismatch_windows_scores.csv")
        receipt.update(windows_scores_sha256=digest(backup),
                       windows_fallback_file="control4a_mismatch_windows_scores.csv",
                       linux_minus_windows=compare(data, complete_scores(backup)))
        (out / "mismatch-linux-verification.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        (out / "mismatch_inputs.csv").unlink()

        indep_argument = []
        preserve_existing_independent = False
        if independent:
            table = out / "control4a_indep_scores.csv"
            folder = args.linux_output or args.assets.parent / "evaluation/indep"
            data, receipt = linux_scores(folder, "indep", manifest, table)
            receipt.update(unique_png_sha256=len({r["image_sha256"] for r in data.values()}))
            (out / "indep-metric-receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
            indep_argument = ["--indep", table]
            run("plot_controls.py", "--out", out, "visual", "--stage0-csv", stage0_csv,
                "--references", REF, "--indep", args.assets / "images", "--text", TEXT,
                "--r055", R055, "--r220", R220)
            if (out / "fig_task4_visual_examples.jpg").stat().st_size >= 3_000_000:
                raise ValueError("Visual comparison exceeds the 3 MB limit")
        elif (HERE / "control4a_indep_scores.csv").exists():
            indep_argument = ["--indep", HERE / "control4a_indep_scores.csv"]
            preserve_existing_independent = True
        run_eval("report", "--stage0-csv", stage0_csv, "--a6-csv", A6, "--archive-csd", CSD,
                 "--archive-csd", HERE / "r_text_csd_archive.csv", "--out", out,
                 "--mismatch", mismatch, *indep_argument)
        run("plot_controls.py", "--out", out, "plot", "--summary", out / "four_tier_summary.csv")
        revise_text(out, independent or preserve_existing_independent)
        # Preserve the old main table before replacing it, including on an interrupted copy.
        fallback = out / "control4a_mismatch_windows_scores.csv"
        if fallback.exists():
            shutil.copyfile(fallback, HERE / fallback.name)
        for p in out.iterdir():
            if p != fallback:
                p.replace(HERE / p.name)
    files = sorted(p for p in HERE.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    (HERE / "SHA256SUMS").write_text("".join(f"{digest(p)}  {p.name}" + chr(10) for p in files),
                                    encoding="utf-8")


if __name__ == "__main__":
    main()




