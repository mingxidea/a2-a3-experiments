"""Verify the frozen Linux codec NR run and compare hashes matched to the Windows run."""
import argparse
import csv
from hashlib import file_digest
import json
import math
from pathlib import Path
from statistics import mean

from run_nr_supplement_linux import EXPECTED

RESULTS = Path(__file__).resolve().parent
COLUMNS = dict(topiq_nr="official_topiq_nr_cpu", liqe="liqe_cpu")
IDENTITY = ("image_sha256", "codec", "setting", "source", "stream_bytes", "bpp")


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def normalize(row):
    codec = row["codec"].removesuffix("-resampled")
    return (row["image_sha256"], codec, row["setting"], row["source"],
            int(row["stream_bytes"]), float(row["bpp"]))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        data = list(csv.DictReader(stream))
    index = {normalize(row): row for row in data}
    if len(data) != 504 or len(index) != 504 or len({key[0] for key in index}) != 504:
        raise ValueError(f"Expected 504 unique decoded hashes: {path}")
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("linux_scores", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    windows = RESULTS / "windows-nr"
    if not (windows / "nr-supplement.csv").is_file():
        windows = RESULTS
    old_path = windows / "nr-supplement.csv"
    old_receipt = json.loads((windows / "nr-supplement-receipt.json").read_bytes())
    linux_receipt_path = args.linux_scores.with_suffix(".receipt.json")
    current_receipt = json.loads(linux_receipt_path.read_bytes())
    if (sha(old_path) != old_receipt["outputs_sha256"][old_path.name]
            or sha(args.linux_scores) != current_receipt["output_sha256"]
            or sha(args.manifest) != current_receipt["inputs_sha256"]
            or current_receipt["rows"] != 504 or current_receipt["packages"] != EXPECTED
            or current_receipt["separate_cpu_pids"] is not True):
        raise ValueError("Frozen Linux runtime, input, or output checksum differs")
    old = rows(old_path)
    current = rows(args.linux_scores)
    manifest = rows(args.manifest)
    if old.keys() != current.keys() or manifest.keys() != current.keys():
        raise ValueError("Linux/Windows image hashes, source identities, or rates differ")
    if len({worker["pid"] for worker in current_receipt["workers"].values()}) != 2:
        raise ValueError("Linux official workers did not report two independent PIDs")
    metrics = {}
    for metric, column in COLUMNS.items():
        before = old_receipt["workers"][metric]
        worker = current_receipt["workers"][metric]
        if (worker["protocol"] != before["protocol"]
                or set(worker["weights_sha256"].values()) != set(before["weights_sha256"].values())
                or worker["scored"] != 504 or worker["missing"] != 0
                or worker["inferences"] != 504 or worker["cache_hits"] != 0):
            raise ValueError(f"Frozen worker process checks failed for {metric}")
        differences = [float(current[key][column]) - float(old[key][column]) for key in current]
        if not all(math.isfinite(value) for value in differences):
            raise ValueError(f"Nonfinite paired score difference for {metric}")
        metrics[column] = dict(pid=worker["pid"], mean_linux_minus_windows=mean(differences),
                               mean_absolute_difference=mean(abs(value) for value in differences),
                               max_absolute_difference=max(abs(value) for value in differences))
    result = dict(rows=504, packages=current_receipt["packages"], linux_receipt_sha256=sha(linux_receipt_path),
                  linux_scores_sha256=sha(args.linux_scores), windows_scores_sha256=sha(old_path),
                  manifest_sha256=sha(args.manifest), metrics=metrics)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
