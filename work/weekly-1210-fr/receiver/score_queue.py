"""Wait for complete downloads and run the frozen evaluator serially."""
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time


PANELS = (
    ("S1_half_amplitude", 60),
    ("No_Style_S0", 12),
    ("No_Style_S1", 12),
    ("Early_content_only", 60),
    ("T2_uniform_relaxed__S0_baseline", 60),
    ("T2_uniform_relaxed__S1_early_content_ramp", 60),
    ("S1_quarter_amplitude", 60),
)


def ready(manifest, name, count):
    if not manifest.is_file():
        return False
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != count or any(row.get("scheme") != name or not row.get("image") for row in rows):
        return False
    for row in rows:
        png = manifest.parent.joinpath(*PurePosixPath(row["image"]).parts[-2:])
        if not png.is_file() or not png.with_suffix(".json").is_file():
            return False
    return True


def already_scored(manifest, output):
    receipt = output.with_suffix(".receipt.json")
    if not (manifest.is_file() and output.is_file() and receipt.is_file()):
        return False
    report = json.loads(receipt.read_bytes())
    return (report["manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
            and report["scores_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest())


def main():
    receiver = Path(__file__).resolve().parent
    work = receiver.parent
    pending = {name: count for name, count in PANELS if not already_scored(
        work / "download" / name / "manifest.csv", work / "scores" / name / "scores.csv")}
    while pending:
        available = {name: work / "download" / name / "manifest.csv" for name, count in pending.items()
                     if ready(work / "download" / name / "manifest.csv", name, count)}
        for name, manifest in available.items():
            output = work / "scores" / name / "scores.csv"
            print(f"Scoring {name} from {manifest}", flush=True)
            subprocess.run([sys.executable, "-B", str(receiver / "score_local.py"), "--manifest", str(manifest),
                            "--output", str(output)], check=True)
            del pending[name]
            print(f"Completed {name}: {output}", flush=True)
        if pending:
            time.sleep(15)


if __name__ == "__main__":
    main()
