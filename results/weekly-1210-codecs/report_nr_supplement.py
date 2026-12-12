"""Publish hash-verified official NR worker outputs and Kodak24 comparisons."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
from statistics import mean
import sys
import subprocess

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
WORK = ROOT / "work/weekly-1210-codecs/nr-supplement"
FROZEN = ROOT / "results/weekly-1210-fr/step-count/official_nr_receipt.json"
COLUMNS = dict(topiq_nr="official_topiq_nr_cpu", liqe="liqe_cpu")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def runtime_check():
    control = WORK / "runtime-check"
    reference = FROZEN.with_name("frozen_scores.csv")
    manifest = control / "input.csv"
    historical = {row["id"]: row for row in read_csv(reference)}
    records = []
    for metric, column in COLUMNS.items():
        scores = control / "scores" / f"{metric}.current.json"
        if not scores.exists():
            continue
        inputs = read_csv(manifest)
        values = json.loads(scores.read_bytes())
        for row, value in zip(inputs, values, strict=True):
            expected = historical[row["id"]]
            if row["image_sha256"] != expected["image_sha256"]:
                raise ValueError("Runtime control image hash mismatch")
            records.append(dict(id=row["id"], metric=metric, historical=float(expected[column]),
                                current=value[metric], absolute_difference=abs(value[metric]-float(expected[column]))))
    return dict(historical_receipt_sha256=sha(FROZEN), historical_scores_sha256=sha(reference),
                scores=records)


def windows_workers(input_path, rows):
    frozen = json.loads(FROZEN.read_bytes())["workers"]
    workers = {}
    outputs = {}
    for metric in COLUMNS:
        score_dir = WORK / "scores"
        parallel = WORK / "liqe-parallel/scores"
        if metric == "liqe" and (parallel / "liqe.current.json").is_file():
            score_dir = parallel
        receipt = json.loads((score_dir / f"{metric}.receipt.json").read_bytes())
        result = score_dir / f"{metric}.current.json"
        values = [float(value[metric]) for value in json.loads(result.read_bytes())]
        if (receipt["missing"] or receipt["scored"] != len(rows) or len(values) != len(rows)
                or receipt["inventory_sha256"] != sha(input_path)
                or receipt["protocol"] != frozen[metric]["protocol"]
                or set(receipt["weights_sha256"].values()) != set(frozen[metric]["weights_sha256"].values())
                or not all(math.isfinite(value) for value in values)):
            raise ValueError(f"Invalid official worker receipt for {metric}")
        workers[metric] = dict(receipt, output_sha256=sha(result), device="cpu")
        if metric == "liqe":
            text_cache = ROOT / "work/kodak-nr/liqe/torch/hub/pyiqa/liqe_text_feat.pt"
            text_digest = sha(text_cache)
            if text_digest != frozen[metric]["text_cache_sha256"]:
                raise ValueError("LIQE text feature cache SHA-256 differs from frozen receipt")
            workers[metric]["text_cache_sha256"] = text_digest
        attempts = WORK / f"{metric}-attempts.jsonl"
        if attempts.exists():
            history = [json.loads(line) for line in attempts.read_text(encoding="utf-8").splitlines()]
            workers[metric]["launcher_attempts"] = history
            workers[metric]["cache_entries_before_pid_logging"] = history[0]["cache_entries_before"] if history else 0
        workers[metric]["scores_file"] = result.relative_to(ROOT).as_posix()
        outputs[metric] = values
    if len({record["pid"] for record in workers.values()}) != 2:
        raise ValueError("Expected independent worker processes")
    runtime = {module: importlib.metadata.version(module)
               for module in ("torch", "torchvision", "transformers", "numpy", "Pillow")}
    runtime.update(pyiqa="0.1.13 (vendored)", topiq_timm="1.0.32 (vendored)",
                   python=sys.version, platform=sys.platform, torch_cpu_threads=1)
    return workers, outputs, dict(runtime=runtime, runtime_recheck=runtime_check())


def linux_workers(folder, rows):
    scores = folder / "nr-supplement-linux.csv"
    receipt = scores.with_suffix(".receipt.json")
    comparison = folder / "linux-vs-windows-verification.json"
    subprocess.run([sys.executable, str(OUT / "verify_nr_supplement_linux.py"), str(scores),
                    "--manifest", str(folder / "inputs.csv"), "--output", str(comparison)], check=True)
    raw = json.loads(receipt.read_bytes())
    by_hash = {row["image_sha256"]: row for row in read_csv(scores)}
    outputs = {metric: [float(by_hash[row["image_sha256"]][column]) for row in rows]
               for metric, column in COLUMNS.items()}
    details = dict(runtime=dict(raw["packages"], torch=raw["torch"], platform="linux"),
                   raw_linux_receipt_sha256=sha(receipt), raw_linux_scores_sha256=sha(scores),
                   linux_input_manifest_sha256=sha(folder / "inputs.csv"),
                   linux_windows_verification_sha256=sha(comparison))
    return raw["workers"], outputs, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--linux-dir", type=Path, help="Verified Linux evidence directory")
    args = parser.parse_args()
    output = OUT if args.linux_dir else OUT / "windows-nr"
    output.mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from plot import FAMILIES

    input_path = WORK / "input.csv"
    rows = read_csv(input_path)
    identity = [(r["codec"], r["setting"], r["source"]) for r in rows]
    if len(rows) != 504 or len(set(identity)) != 504 or len({r["image_sha256"] for r in rows}) != 504:
        raise ValueError("Expected 504 distinct codec/setting/source rows")
    fixed = OUT / "fixed-settings.csv"
    fixed_sha = sha(fixed)
    if args.linux_dir:
        workers, outputs, details = linux_workers(args.linux_dir, rows)
    else:
        workers, outputs, details = windows_workers(input_path, rows)
    supplement = []
    groups = {}
    for index, row in enumerate(rows):
        item = {key: row[key] for key in ("codec", "setting", "source", "image", "image_sha256", "stream_bytes", "bpp")}
        if item["codec"] == "LIC-TCM-resampled":
            item["codec"] = "LIC-TCM"
        stream = ROOT / row["stream"]
        packet_bytes = stream.stat().st_size
        if (packet_bytes != int(row["stream_bytes"]) or sha(stream) != row["stream_sha256"]
                or not math.isclose(float(row["bpp"]), packet_bytes * 8 / 393216)):
            raise ValueError(f"Physical stream verification failed: {stream}")
        for metric, column in COLUMNS.items():
            item[column] = outputs[metric][index]
        supplement.append(item)
        groups.setdefault((item["codec"], item["setting"]), []).append(item)
    if len(groups) != 21 or any(len(group) != 24 for group in groups.values()):
        raise ValueError("Expected 21 settings with 24 images each")
    metrics = ("psnr_db", "ssim", "ms_ssim", "dino_mix", "lpips", *COLUMNS.values())
    summary = []
    matched = set()
    for row in read_csv(fixed):
        codec, setting = row["codec"], row["setting"]
        group = groups.get((codec, setting))
        if group is None and codec != "A3-installed":
            continue
        item = {key: row[key] for key in ("codec", "setting", "n", "mean_bpp", "max_bpp")}
        item.update({metric: row.get(metric, "") for metric in metrics})
        if group:
            matched.add((codec, setting))
            if not math.isclose(float(row["mean_bpp"]), mean(float(r["bpp"]) for r in group)):
                raise ValueError(f"Rate mismatch for {codec}/{setting}")
            item.update({column: mean(r[column] for r in group) for column in COLUMNS.values()})
        else:
            for historical, column in COLUMNS.items():
                item[column] = row[historical]
        source = "frozen Linux CPU" if args.linux_dir else "Windows CPU"
        item["nr_source"] = source if group else "historical A3"
        summary.append(item)
    if matched != set(groups):
        raise ValueError("Some scored settings are missing from the fixed-settings comparison")
    extract = output / "nr-supplement.csv"
    table = output / "fixed-settings-with-nr.csv"
    save_csv(extract, supplement)
    save_csv(table, summary)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    labels = ("RGB PSNR (dB)", "DINOv2-Spatial similarity", "Official TOPIQ-NR", "LIQE")
    for axis, metric, label in zip(axes.flat, ("psnr_db", "dino_mix", *COLUMNS.values()), labels, strict=True):
        for codec, (name, color, marker) in FAMILIES.items():
            family = [row for row in summary if row["codec"] == codec and row[metric]]
            path_tokens = ("bicubic", "1of", "scale", "1over", "down", "s1_", "-s1", "_s1")
            for resized in (False, True):
                points = sorted(
                    (row for row in family if any(token in row["setting"].lower() for token in path_tokens) == resized),
                    key=lambda row: float(row["mean_bpp"]),
                )
                if points:
                    axis.plot([float(row["mean_bpp"]) for row in points],
                              [float(row[metric]) for row in points],
                              color=color, marker=marker, linestyle="--" if resized else "-",
                              markerfacecolor="white" if resized else color, markersize=4,
                              linewidth=1, label=name if not resized or len(points) == len(family) else None)
        axis.set(xscale="log", xlabel="Mean complete-file rate (bpp)", ylabel=label)
        axis.grid(axis="y", alpha=.3)
        axis.legend(ncol=2, fontsize=8)
    fig.suptitle("Kodak24 rate and quality • fixed settings • each point averages 24 sources")
    fig.supxlabel("Dashed lines and open markers indicate external resizing.", fontsize=9)
    figures = [output / f"kodak24-rate-quality-with-nr.{ext}" for ext in ("png", "pdf")]
    for path in figures:
        fig.savefig(path, dpi=190)
    plt.close(fig)

    if sha(fixed) != fixed_sha:
        raise ValueError("Source fixed settings changed during reporting")
    receipt = dict(rows=len(rows), settings=len(groups), inputs_sha256=sha(input_path),
                   fixed_settings_sha256=fixed_sha, frozen_weights_and_worker_verified=True,
                   frozen_linux_environment_reproduced=bool(args.linux_dir), workers=workers,
                   **details,
                   outputs_sha256={p.name: sha(p) for p in (extract, table, *figures)})
    (output / "nr-supplement-receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
