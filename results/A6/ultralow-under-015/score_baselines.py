"""Score the A6 ultra-low-rate conventional baselines with the frozen A5 backends.

The A6 budget slices need ``dino_mix``, ``lpips``, official ``TOPIQ-NR`` and ``LIQE`` for every
VTM 4:4:4 and CompressAI (MBT2018 / Cheng2020-anchor) point that could cover the
``0.005 / 0.0075 / 0.010 / 0.015`` bpp budgets on all 24 Kodak24 sources.  The archived A5
frontier only reached ``0.015`` for some families, so the new ultra-low settings produced by
the baseline encoders must be scored with exactly the same frozen backends the A3 arm uses:

* ``predict_decoupled_a5.py`` for ``dino_*`` and, with ``--with-official-quality``, the CPU
  subprocess ``official_topiq_nr_cpu`` / ``liqe_cpu``;
* ``lpips_a6.py`` for ``lpips_cpu``.

Both baseline families are scored in one pass and written back onto their manifests, so the
aggregation layer (``aggregate_a6.py``) picks them up unchanged.
"""
import argparse
import csv
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
REFERENCE = Path(os.environ.get(
    "A6_REFERENCE_ROOT", "/root/cloud-storage/A3-kodak24-lowrate-20261205/results/reference"))
VTM = Path(os.environ.get("A6_VTM_DIR", "/root/a6/baselines/vtm"))
LEARNED = Path(os.environ.get("A6_LEARNED_DIR", "/root/a6/baselines/learned"))
OUT = Path(os.environ.get("A6_BASELINE_OUT", "/root/a6/baselines"))
ENV = os.environ.get("A6_EVAL_PYTHON", "/tmp/a5-nr-env/bin/python")


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows, columns=None):
    rows = list(rows)
    columns = list(columns or dict.fromkeys(key for row in rows for key in row))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return path


def manifests():
    """(name, manifest path, row -> absolute image path) for every baseline family present."""
    found = []
    vtm = VTM / "baselines_vtm_ultralow.csv"
    if vtm.is_file():
        found.append(("vtm", vtm, lambda row: VTM / row["image"]))
    learned = LEARNED / "baselines_learned_ultralow.csv"
    if learned.is_file():
        found.append(("learned", learned, lambda row: LEARNED / row["image"]))
    return found


def flatten():
    rows, provenance = [], []
    for family, path, resolve in manifests():
        for row in read(path):
            image = resolve(row).resolve()
            reference = (REFERENCE / f"{row['source']}.png").resolve()
            if not image.is_file() or not reference.is_file():
                raise SystemExit(f"missing baseline asset for {row['source']}: {image} / {reference}")
            identifier = f"{family}|{row.get('base_codec', row['codec'])}|{row['setting']}|{row['source']}"
            rows.append(dict(id=identifier, image=str(image), reference=str(reference),
                             style="Vector", family=family,
                             base_codec=row.get("base_codec", row["codec"]),
                             setting=row["setting"], source=row["source"]))
            provenance.append(row)
    if not rows:
        raise SystemExit("no baseline manifests found")
    keys = [row["id"] for row in rows]
    if len(set(keys)) != len(keys):
        raise SystemExit("duplicate baseline row ids")
    return rows, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--reuse", action="store_true", help="reuse an existing score table")
    parser.add_argument("--output", type=Path, default=OUT / "baselines_ultralow_scored.csv")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    rows, provenance = flatten()
    print(f"{len(rows)} baseline rows from {len(manifests())} manifest(s)", flush=True)
    inputs = OUT / "baseline_inputs.csv"
    write(inputs, [{key: row[key] for key in ("id", "image", "reference", "style")} for row in rows])

    a5_out = OUT / "baseline_a5.csv"
    lp_out = OUT / "baseline_lpips.csv"
    if not args.reuse or not (a5_out.is_file() and lp_out.is_file()):
        command = [ENV, "-B", str(Path("/root/cloud-storage/A5-20261208/results/A5/decoupled-eval")
                                  / "predict_decoupled_a5.py"),
                   "--input", str(inputs), "--asset-root", "/", "--output", str(a5_out),
                   "--config", "/root/cloud-storage/A5-20261208/results/A5/decoupled-eval/cloud_paths.json",
                   "--device", args.device, "--batch-size", str(args.batch_size),
                   "--with-official-quality"]
        print("+", " ".join(command), flush=True)
        subprocess.run(command, check=True, cwd="/root/cloud-storage/A5-20261208/results/A5/decoupled-eval",
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        module("evaluate_ultralow").run_lpips(inputs, lp_out)

    a5 = {row["id"]: row for row in read(a5_out)}
    evaluation = module("evaluate_ultralow")
    lpips = evaluation.read_lpips(lp_out, inputs)
    if set(a5) != set(lpips):
        raise SystemExit("lpips/a5 row sets differ")
    scored = []
    for source_row, original in zip(rows, provenance):
        metrics = a5[source_row["id"]]
        entry = dict(original)
        entry["lpips_cpu"] = float(lpips[source_row["id"]]["lpips"])
        for key in ("dino_cls", "dino_patch4x4_mean", "dino_patch_p20", "dino_mix",
                    "official_topiq_nr_cpu", "liqe_cpu"):
            entry[key] = float(metrics[key])
        entry["scored"] = 1
        scored.append(entry)
    write(args.output, scored)

    coverage = {}
    for row in scored:
        key = (row.get("base_codec", row["codec"]), row["setting"])
        bucket = coverage.setdefault(key, dict(codec=key[0], setting=key[1], n=0, bpp_min=1e9,
                                               bpp_max=0.0, bpp_sum=0.0, n_at_005=0, n_at_0075=0,
                                               n_at_010=0, n_at_015=0, dino_mix=[], lpips=[],
                                               official_topiq_nr=[], liqe=[]))
        bpp = float(row["bpp"])
        bucket["n"] += 1
        bucket["bpp_min"] = min(bucket["bpp_min"], bpp)
        bucket["bpp_max"] = max(bucket["bpp_max"], bpp)
        bucket["bpp_sum"] += bpp
        for limit, name in ((0.005, "n_at_005"), (0.0075, "n_at_0075"), (0.010, "n_at_010"), (0.015, "n_at_015")):
            bucket[name] += int(bpp <= limit)
        bucket["dino_mix"].append(row["dino_mix"])
        bucket["lpips"].append(row["lpips_cpu"])
        bucket["official_topiq_nr"].append(row["official_topiq_nr_cpu"])
        bucket["liqe"].append(row["liqe_cpu"])
    summary = []
    for key in sorted(coverage):
        bucket = dict(coverage[key])
        for metric in ("dino_mix", "lpips", "official_topiq_nr", "liqe"):
            values = bucket.pop(metric)
            bucket[f"{metric}_mean"] = sum(values) / len(values)
        bucket["bpp_mean"] = bucket.pop("bpp_sum") / bucket["n"]
        summary.append(bucket)
    write(OUT / "baselines_ultralow_coverage_scored.csv", summary)

    receipt = dict(rows=len(scored), manifests=[str(path) for _, path, _ in manifests()],
                   a5=json.loads(a5_out.with_suffix(".receipt.json").read_text()).get("official_workers"),
                   output=str(args.output), device=args.device)
    (OUT / "baseline_scoring_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    best = sorted(summary, key=lambda row: (-row["n_at_005"], row["bpp_max"]))[:5]
    print(json.dumps([{k: row[k] for k in ("codec", "setting", "n", "bpp_max", "n_at_005", "n_at_0075")}
                      for row in best], indent=1))
    print(f"wrote {args.output} ({len(scored)} rows)")


if __name__ == "__main__":
    main()
