"""Run the existing A3 official CPU workers with Windows crash recovery."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

root = Path(__file__).resolve().parents[2]
work = root / "work/weekly-1210-codecs/nr-supplement"
results = root / "results/weekly-1210-codecs"
env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", USE_TF="0", HF_HUB_OFFLINE="1",
           PYTHONDONTWRITEBYTECODE="1", PYTHONFAULTHANDLER="1", PYTHONIOENCODING="utf-8",
           MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
env["PYTHONPATH"] = os.pathsep.join(str(root / part) for part in
    ("", "work/weekly-1210-codecs/msillm/deps", "work/topiq/vendor"))
bootstrap = ("import scipy.stats, scipy.optimize, torch, runpy; "
             "torch.set_num_interop_threads(1); set_threads=torch.set_num_threads; "
             "torch.set_num_threads=lambda requested: set_threads(1); "
             "runpy.run_path('results/A3/rd-k32768/score.py',run_name='__main__')")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def prepare():
    work.mkdir(parents=True, exist_ok=True)
    manifest = work / "input.csv"
    rows = []
    for item in read_csv(results / "comparison-inputs.csv"):
        panel = root / item["file"]
        if panel.name != "unified-scores.csv":
            continue
        with panel.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                raise ValueError(f"Baseline table SHA-256 mismatch: {panel}")
        rows.extend(read_csv(panel))
    if len(rows) != 504 or len({row["image_sha256"] for row in rows}) != 504:
        raise ValueError("Expected 504 distinct decoded image hashes")
    if manifest.exists():
        existing = read_csv(manifest)
        key_fields = ("image", "image_sha256", "reference", "reference_sha256",
                      "codec", "setting", "source", "stream_bytes", "bpp")
        if [tuple(row[k] for k in key_fields) for row in rows] != [
            tuple(row[k] for k in key_fields) for row in existing
        ]:
            raise ValueError("Existing inventory differs from verified baseline tables")
        return
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run(metric):
    folder = work if metric == "topiq_nr" else work / "liqe-parallel"
    args = [sys.executable, "-u", "-c", bootstrap, "--worker", metric,
            "--input", str(work / "input.csv"), "--workspace", str(folder),
            "--torch-hub", str(root / "work/kodak-nr/liqe/torch/hub")]
    cache = folder / "scores" / f"{metric}.json"
    audit = work / f"{metric}-attempts.jsonl"
    attempts = 0
    with audit.open("a", encoding="utf-8") as receipts:
        for _ in range(80):
            start = len(json.loads(cache.read_bytes())) if cache.exists() else 0
            with (work / f"{metric}-retry.log").open("a", encoding="utf-8") as log:
                process = subprocess.Popen(args, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
                receipts.write(json.dumps(dict(pid=process.pid, cache_entries_before=start, event="started"))+"\n")
                receipts.flush()
                code = process.wait()
            done = len(json.loads(cache.read_bytes())) if cache.exists() else 0
            receipts.write(json.dumps(dict(pid=process.pid, returncode=code, completed_cache_entries=done, event="finished"))+"\n")
            receipts.flush()
            print(metric, process.pid, code, done, flush=True)
            if code == 0:
                return
            attempts = attempts+1 if start == done else 0
            if code not in (-1073741819, 3221225477) or attempts >= 3:
                break
    raise RuntimeError(f"Inference did not complete: {metric}")


if __name__ == "__main__":
    prepare()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for future in [pool.submit(run, name) for name in ("topiq_nr", "liqe")]:
            future.result()
    subprocess.run([sys.executable, str(results / "report_nr_supplement.py")],
                   cwd=root, env=env, check=True)
