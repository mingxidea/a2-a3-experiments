"""CPU-only LPIPS adapter around the frozen A3 metric worker.

``score_rows`` shells out to ``/root/repo/results/A3/rd-k32768/score.py --worker
lpips`` exactly like ``results/A5/kodak24-pareto-8rate/score_extension.py`` does:
a subprocess with ``CUDA_VISIBLE_DEVICES=""``, its own workspace, its own receipt
(PID differs from the driver), and the metric cache written under ``scores/``.
Values are read back from the worker's ``scores/lpips.json`` cache (verified to
contain every value) and ``scores/lpips.current.json`` (input order).

Archive scale: the A3 CSV ``lpips`` column is the *historical GPU* value (cuDNN TF32);
the matching CPU archive is ``results/A4/phase0-audit/lpips_eight_rates.csv``
(``lpips_cpu``, same 960 images, arm64 CPU recon). These CPU fp32 values match
``lpips_cpu`` to ~1e-7 and the historical column to ~1e-4, which is that archive's own
CPU-vs-GPU floor (max 2.75e-4 in A4 ``lpips_receipt.json``).

CLI: ``python lpips_a6.py --input rows.csv --asset-root /root/repo \
        --workspace /root/a6/lpips/work/run --hub /root/a6/lpips/hub``
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import time
from pathlib import Path

REPO = Path("/root/repo")
SCORER = REPO / "results" / "A3" / "rd-k32768" / "score.py"
DEFAULT_PYTHON = "/tmp/a5-nr-env/bin/python"
DEFAULT_HUB = Path("/root/a6/lpips/hub")
METRIC = "lpips"

# Receipt of the most recent score_rows() call (worker pid, counts, hashes).
LAST_RECEIPT = None


def _manifest_path(value, asset_root):
    """Map a caller path onto what score.py resolves as ``ROOT / row[field]``."""
    path = Path(value).expanduser()
    target = path if path.is_absolute() else Path(asset_root) / path
    target = target.resolve()
    try:
        return target.relative_to(REPO).as_posix()
    except ValueError:
        return str(target)


def _manifest_row(row, asset_root):
    record = {
        "id": str(row.get("id") or row.get("key") or ""),
        "image": _manifest_path(row["image"], asset_root),
        "reference": _manifest_path(row["reference"], asset_root),
        "style": str(row.get("style") or ""),
    }
    for field in ("image_sha256", "reference_sha256", "sha256"):
        if row.get(field):
            record[field] = str(row[field])
    return record


def score_rows(rows, asset_root, workspace, hub, python=DEFAULT_PYTHON):
    """Score ``rows`` with the frozen LPIPS worker.

    rows: list of dict with ``image`` (rel path), ``reference`` (rel path); optional
    ``style`` and ``image_sha256``/``reference_sha256`` are forwarded for the
    worker's own inventory hash check. ``asset_root`` is the base for relative
    paths (score.py itself resolves against ``/root/repo``).

    Returns a list of dicts with ``lpips`` in the same order as ``rows``.
    """
    global LAST_RECEIPT
    records = [_manifest_row(row, asset_root) for row in rows]
    work = Path(workspace)
    work.mkdir(parents=True, exist_ok=True)
    manifest = work / "inputs.lpips.json"
    manifest.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    hub = Path(hub)
    env = dict(os.environ)
    env.update({
        "CUDA_VISIBLE_DEVICES": "",
        "TORCH_HOME": str(hub),
        "A3_SCORE_TORCH_HUB": str(hub),
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "USE_TF": "0",
    })
    command = [str(python), "-B", str(SCORER), "--worker", METRIC,
               "--input", str(manifest), "--workspace", str(work),
               "--torch-hub", str(hub)]
    started = time.time()
    proc = subprocess.run(command, cwd=str(REPO), env=env, capture_output=True, text=True)
    elapsed = time.time() - started
    log = work / "lpips_worker.log"
    log.write_text(proc.stdout + proc.stderr, encoding="utf-8")
    if proc.returncode:
        raise RuntimeError(f"lpips worker failed ({proc.returncode}); log: {log}\n"
                           f"{(proc.stderr or proc.stdout)[-2000:]}")

    scores = work / "scores"
    cache = json.loads((scores / f"{METRIC}.json").read_text(encoding="utf-8"))
    ordered = json.loads((scores / f"{METRIC}.current.json").read_text(encoding="utf-8"))
    receipt = json.loads((scores / f"{METRIC}.receipt.json").read_text(encoding="utf-8"))
    if len(ordered) != len(records):
        raise RuntimeError(f"worker returned {len(ordered)} values for {len(records)} rows")
    if receipt.get("scored") != len(records):
        raise RuntimeError(f"worker scored {receipt.get('scored')} of {len(records)} rows")
    if receipt.get("pid") == os.getpid():
        raise RuntimeError("worker pid equals driver pid; not an independent process")

    values = [float(entry[METRIC]) for entry in ordered]
    cached = {float(value[METRIC]) for value in cache.values() if value}
    absent = [v for v in values if v not in cached]
    if absent:
        raise RuntimeError(f"{len(absent)} values missing from {scores / (METRIC + '.json')}")

    LAST_RECEIPT = dict(receipt)
    LAST_RECEIPT.update({
        "driver_pid": os.getpid(),
        "runs": 1,
        "elapsed_s": round(elapsed, 3),
        "workspace": str(work),
        "manifest": str(manifest),
        "command": command,
        "lpips_cache_entries": len(cache),
    })
    return [{"lpips": value} for value in values]


def _read_rows(path):
    source = Path(path)
    if source.suffix.lower() == ".json":
        return json.loads(source.read_text(encoding="utf-8"))
    with source.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--asset-root", default=str(REPO))
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--hub", default=str(DEFAULT_HUB))
    parser.add_argument("--python", default=DEFAULT_PYTHON)
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    rows = _read_rows(args.input)
    values = score_rows(rows, args.asset_root, args.workspace, args.hub, python=args.python)
    payload = {"rows": len(values),
               "lpips": [value["lpips"] for value in values],
               "receipt": LAST_RECEIPT}
    text = json.dumps(payload, indent=2)
    print(text)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
