"""Score Kodak24 baselines with the existing frozen A3 workers and resumable caches."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from kodak24 import A3, HERE, OLD, ROOT, WORKERS, from_json, sha, write

SCORE = A3 / "score.py"


def seed(cache, worker):
    output = cache / "scores" / f"{worker}.json"
    if output.is_file():
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    values = {}
    for directory in (A3 / "scores", OLD / "native-scoring/scores", OLD / "scores"):
        path = directory / output.name
        if path.is_file():
            values.update(from_json(path))
    output.write_text(json.dumps(values, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def run(snapshot, cache, metrics, cpu, pause_marker=None):
    signature = sha(snapshot)
    logdir = cache / "scoring-logs"
    logdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    paths = (Path.home() / "AppData/Local/Temp/a3-score-packages", ROOT / "work/kodak-nr/liqe/vendor",
             ROOT / "work/topiq/vendor")
    env["PYTHONPATH"] = os.pathsep.join([*(str(p) for p in paths if p.is_dir()),
                                       *([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])])
    env["TRANSFORMERS_VERBOSITY"] = "error"
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = "2"
    failed = []
    for metric in metrics:
        seed(cache, metric)
        receipt = cache / "scores" / f"{metric}.receipt.json"
        if receipt.is_file():
            status = from_json(receipt)
            if status["inventory_sha256"] == signature and status["missing"] == 0:
                print(f"{metric}: current complete receipt, skip", flush=True)
                continue
        log = logdir / f"{signature[:12]}-{metric}-{'cpu' if cpu else 'gpu'}.log"
        py = [sys.executable, "-X", "faulthandler", "-u"]
        fallback = ["-c", "import runpy,sys,torch; torch.backends.mkldnn.enabled=False; "
                          "sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')"]
        options = [str(SCORE), "--input", str(snapshot), "--workspace", str(cache), "--worker", metric]
        disable_onednn = cpu and metric == "ms_ssim"
        with log.open("wb") as out:
            metric_cache = cache / "scores" / f"{metric}.json"
            for _ in range(4):
                size = metric_cache.stat().st_size
                command = [*py, *(fallback if disable_onednn else []), *options]
                if pause_marker is None:
                    result = subprocess.run(command, env=env, stdout=out, stderr=subprocess.STDOUT)
                else:
                    with subprocess.Popen(command, env=env, stdout=out, stderr=subprocess.STDOUT) as result:
                        while result.poll() is None:
                            if pause_marker.exists():
                                result.terminate()
                                result.wait()
                                print(f"{metric}: released worker with cached progress", flush=True)
                                return [metric]
                            try:
                                result.wait(timeout=2)
                            except subprocess.TimeoutExpired:
                                continue
                if not result.returncode:
                    break
                if cpu and result.returncode == 3221225477 and not disable_onednn:
                    disable_onednn = True
                    out.write(b"\nWindows CPU access violation. Retry the frozen scorer without oneDNN.\n")
                    out.flush()
                    continue
                if metric_cache.stat().st_size <= size:
                    break
                out.write(b"\nRetrying from incremental cache.\n")
                out.flush()
        if result.returncode != 0:
            failed.append(metric)
            print(f"{metric}: exit={result.returncode}; preserved incremental cache and log {log}", flush=True)
        else:
            r = from_json(receipt)
            print(f"{metric}: scored={r['scored']}; cache={r['cache_hits']}; new={r['inferences']}", flush=True)
    return failed


def merge(snapshot, cache):
    signature = sha(snapshot)
    rows = from_json(snapshot)
    for metric in WORKERS:
        folder = cache / "scores"
        r = from_json(folder / f"{metric}.receipt.json")
        assert r["inventory_sha256"] == signature
        values = from_json(folder / f"{metric}.current.json")
        for row, item in zip(rows, values, strict=True):
            if not item:
                raise ValueError(f"Missing {metric}: {row['image']}")
            row.update(item)
    name = f"scored-{signature[:12]}.csv"
    write(cache / name, rows)
    return cache / name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--finish", action="store_true")
    parser.add_argument("--pause-marker", type=Path)
    parser.add_argument("--metrics", nargs="+", choices=WORKERS, default=WORKERS)
    args = parser.parse_args()
    snapshot = args.snapshot or Path((HERE / "current_inventory.txt").read_text(encoding="utf-8"))
    if run(snapshot, args.data, args.metrics, args.cpu, args.pause_marker):
        raise SystemExit(1)
    if args.finish:
        from kodak24 import finish
        finish(snapshot, merge(snapshot, args.data), args.data)
